"""
Extension experiments on a fixed train/test split. No brain data needed.

Test set: the first 600 subjects with FC-eligible scans (the same people the
sampled models and brain arms use). Train pool: everyone else. Anything shown
to the LLM as examples or statistics comes from the train pool only.

Experiments
-----------
probe      Ask the model what it believes the trait-outcome correlations are,
           and compare with the real ones.
ladder     How much do you need to know about someone? Add measured cognitive
           anchors and the 16 self-report scales to the profile.
fix        Can the behavior gap be closed? Give the model 20 worked examples
           (fewshot) or the train-pool correlation table (card).

Usage
-----
    python -m experiments.hcp_validation.extensions probe --models claude-haiku-4-5 claude-sonnet-5
    python -m experiments.hcp_validation.extensions run --model claude-haiku-4-5 --arms anchors card
    python -m experiments.hcp_validation.extensions analyze --model claude-haiku-4-5
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json

import anthropic
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from .common import (AGE_BANDS, ANCHORS, ANCHOR_COLS, NEO_COLS, NEO_NAMES, RESULTS_DIR, ROOT,
                     TARGETS, TARGET_COLS, demo_features, load_behaviour, percentile_rank)
from .llm_arms import SYSTEM, predict_all, request_kwargs

SEED = 0
N_TEST = 600
N_SHOTS = 20
N_BOOT = 2000
SELF_COLS = [t for t in TARGET_COLS if TARGETS[t][0] == "self_report"]
BEHAV_COLS = [t for t in TARGET_COLS if TARGETS[t][0] == "behaviour"]
ARMS = ["anchors", "selfreport", "selfreport_anchors", "fewshot", "card"]
PREDICTORS = NEO_NAMES + ["Female", "Older age band"]


def split(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    eligible = df.index[df["3T_RS-fMRI_Count"] == 4]
    test = eligible[:N_TEST].tolist()
    held = set(test)
    return [s for s in df.index if s not in held], test


def predictor_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = percentile_rank(df[NEO_COLS]).set_axis(NEO_NAMES, axis=1)
    out["Female"] = (df["Gender"] == "F").astype(float)
    out["Older age band"] = df["Age"].map({b: i for i, b in enumerate(AGE_BANDS)}).astype(float)
    return out


def true_correlations(df: pd.DataFrame, subjects: list[str]) -> pd.DataFrame:
    """Rows: targets. Columns: predictors. Pearson r within the given subjects."""
    X = predictor_frame(df).loc[subjects]
    Y = df.loc[subjects, TARGET_COLS]
    return pd.DataFrame({p: [np.corrcoef(X[p], Y[t])[0, 1] for t in TARGET_COLS] for p in PREDICTORS},
                        index=TARGET_COLS)


# ─── Prompts ──────────────────────────────────────────────────────────────────

def profile_text(df: pd.DataFrame, pct: pd.DataFrame, s: str, anchors: bool, selfreport: bool) -> list[str]:
    lines = [f"- Gender: {'female' if df.at[s, 'Gender'] == 'F' else 'male'}", f"- Age band: {df.at[s, 'Age']}",
             "- Big Five personality, as percentile rank within the study sample:"]
    lines += [f"    {name}: {int(pct.at[s, col])}" for col, name in zip(NEO_COLS, NEO_NAMES)]
    if anchors:
        lines.append("- Cognitive profile, as percentile rank within the study sample:")
        lines += [f"    {name}: {int(pct.at[s, col])}" for col, name in ANCHORS.items()]
    if selfreport:
        lines.append("- Self-report questionnaire results, as percentile rank within the study sample:")
        lines += [f"    {TARGETS[c][1]}: {int(pct.at[s, c])}" for c in SELF_COLS]
    return lines


def build_prompt(df: pd.DataFrame, pct: pd.DataFrame, s: str, targets: list[str],
                 anchors: bool = False, selfreport: bool = False) -> str:
    lines = ["Participant"] + profile_text(df, pct, s, anchors, selfreport)
    lines += ["", "Measures to estimate (higher percentile = more of what is described)"]
    lines += [f"- {key}: {TARGETS[key][1]}" for key in targets]
    return "\n".join(lines)


def fewshot_block(df: pd.DataFrame, pct: pd.DataFrame, train: list[str]) -> str:
    rng = np.random.default_rng(SEED)
    shots = [train[i] for i in rng.choice(len(train), N_SHOTS, replace=False)]
    parts = ["Below are real participants from the same study with their actual results. "
             "Use them to learn how profiles relate to results in this sample."]
    for i, s in enumerate(shots, 1):
        actual = {t: int(pct.at[s, t]) for t in TARGET_COLS}
        parts += [f"\nExample participant {i}"] + profile_text(df, pct, s, False, False)
        parts.append("Actual percentile ranks: " + json.dumps(actual))
    return "\n".join(parts)


def card_block(df: pd.DataFrame, train: list[str]) -> str:
    corr = true_correlations(df, train)
    parts = ["Reference statistics measured on other participants in the same study: the correlation "
             "between each characteristic and each measure. A correlation of +0.30 means people high on "
             "the characteristic tend to score higher on the measure; values near 0 mean the "
             "characteristic says little. Base your estimates on these relationships.", ""]
    for t in TARGET_COLS:
        parts.append(f"{t}: " + ", ".join(f"{p} {corr.at[t, p]:+.2f}" for p in PREDICTORS))
    return "\n".join(parts)


ARM_SPECS = {  # arm -> (targets, anchors in profile, self-report in profile, shared context)
    "anchors": (TARGET_COLS, True, False, None),
    "selfreport": (BEHAV_COLS, False, True, None),
    "selfreport_anchors": (BEHAV_COLS, True, True, None),
    "fewshot": (TARGET_COLS, False, False, "fewshot"),
    "card": (TARGET_COLS, False, False, "card"),
}


def run(args: argparse.Namespace) -> None:
    df = load_behaviour()
    pct = percentile_rank(df[NEO_COLS + ANCHOR_COLS + TARGET_COLS])
    train, test = split(df)
    context = {"fewshot": fewshot_block(df, pct, train), "card": card_block(df, train), None: None}

    rows = []
    for arm in args.arms:
        targets, anchors, selfreport, ctx = ARM_SPECS[arm]
        extra = context[ctx]
        print(f"Arm '{arm}' on {args.model}: {len(test)} subjects", flush=True)
        prompts, key_of = {}, {}
        for s in test:
            p = build_prompt(df, pct, s, targets, anchors, selfreport)
            k = hashlib.sha256(f"{args.model}\n{SYSTEM}\n{extra}\n{p}".encode()).hexdigest()
            prompts[k], key_of[s] = p, k
        preds = asyncio.run(predict_all(prompts, args.model, args.concurrency, extra, targets))
        rows += [{"subject": s, "target": t, "pred": preds[key_of[s]][t], "arm": f"llm_{arm}"}
                 for s in test if key_of[s] in preds for t in targets]

    out = pd.DataFrame(rows)
    path = RESULTS_DIR / f"pred_ext_{args.model}.csv"
    if path.exists():
        old = pd.read_csv(path, dtype={"subject": str})
        out = pd.concat([old[~old["arm"].isin(out["arm"].unique())], out], ignore_index=True)
    out.to_csv(path, index=False)
    print(f"Wrote {path}")


# ─── Knowledge probe ──────────────────────────────────────────────────────────

PROBE_SYSTEM = (
    "You are an expert in personality psychology and individual differences. You will be asked for "
    "your best estimate of correlations in a specific sample: about 1,200 healthy adults in the "
    "United States aged 22 to 37 (the Human Connectome Project Young Adult study). Respond with a "
    "single JSON object and nothing else."
)


async def probe_model(model: str) -> pd.DataFrame:
    async with anthropic.AsyncAnthropic(max_retries=6) as client:
        async def one(target: str) -> dict:
            prompt = (f"Measure: {TARGETS[target][1]}\n\nEstimate the Pearson correlation between this measure "
                      f"and each of these characteristics in that sample: {', '.join(PREDICTORS)}. "
                      "'Female' is coded 1 for women and 0 for men. 'Older age band' increases with age. "
                      "Respond as a JSON object mapping each characteristic name to a number between -1 and 1.")
            resp = await client.messages.create(model=model, max_tokens=512, system=PROBE_SYSTEM,
                                                messages=[{"role": "user", "content": prompt}],
                                                **request_kwargs(model))
            text = "".join(b.text for b in resp.content if b.type == "text")
            data = json.loads(text[text.find("{"):text.rfind("}") + 1])
            return {p: float(data[p]) for p in PREDICTORS}
        rows = await asyncio.gather(*(one(t) for t in TARGET_COLS))
    return pd.DataFrame(rows, index=TARGET_COLS)


def probe(args: argparse.Namespace) -> None:
    df = load_behaviour()
    truth = true_correlations(df, df.index.tolist())
    truth.round(3).to_csv(RESULTS_DIR / "probe_truth.csv")
    fam = np.array([TARGETS[t][0] for t in TARGET_COLS])
    print(f"{'model':20s} {'family':12s} {'agreement r':>12s} {'sign match':>11s} {'|believed|':>11s} {'|actual|':>9s}")
    for model in args.models:
        path = RESULTS_DIR / f"probe_{model}.csv"
        if path.exists():
            believed = pd.read_csv(path, index_col=0)
        else:
            believed = asyncio.run(probe_model(model))
            believed.round(3).to_csv(path)
        for f in ("self_report", "behaviour"):
            b, a = believed[fam == f].to_numpy().ravel(), truth[fam == f].to_numpy().ravel()
            print(f"{model:20s} {f:12s} {np.corrcoef(b, a)[0, 1]:12.2f} "
                  f"{np.mean(np.sign(b) == np.sign(a)):11.0%} {np.abs(b).mean():11.2f} {np.abs(a).mean():9.2f}")


# ─── Analysis ─────────────────────────────────────────────────────────────────

def ridge_train_test(X: np.ndarray, Y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    sx = StandardScaler().fit(X[tr])
    model = RidgeCV(alphas=np.logspace(-2, 3, 11), alpha_per_target=True).fit(sx.transform(X[tr]), Y[tr])
    return model.predict(sx.transform(X[te]))


def col_r(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    Pc, Yc = P - P.mean(0), Y - Y.mean(0)
    denom = np.sqrt((Pc ** 2).sum(0) * (Yc ** 2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (Pc * Yc).sum(0) / denom, 0.0)


def analyze(args: argparse.Namespace) -> None:
    df = load_behaviour()
    train, test = split(df)
    pos = {s: i for i, s in enumerate(df.index)}
    tr, te = np.array([pos[s] for s in train]), np.array([pos[s] for s in test])
    Y = df[TARGET_COLS].to_numpy(float)
    demo_neo = np.hstack([demo_features(df), df[NEO_COLS].to_numpy(float)])
    anchors, selfrep = df[ANCHOR_COLS].to_numpy(float), df[SELF_COLS].to_numpy(float)

    preds: dict[str, pd.DataFrame] = {}

    def add(name: str, P: np.ndarray, cols: list[str]) -> None:
        preds[name] = pd.DataFrame(P, index=test, columns=cols)

    bidx = [TARGET_COLS.index(t) for t in BEHAV_COLS]
    add("ridge_neo", ridge_train_test(demo_neo, Y, tr, te), TARGET_COLS)
    add("ridge_anchors", ridge_train_test(np.hstack([demo_neo, anchors]), Y, tr, te), TARGET_COLS)
    add("ridge_selfreport", ridge_train_test(np.hstack([demo_neo, selfrep]), Y[:, bidx], tr, te), BEHAV_COLS)
    add("ridge_selfreport_anchors",
        ridge_train_test(np.hstack([demo_neo, selfrep, anchors]), Y[:, bidx], tr, te), BEHAV_COLS)

    for fname in (f"pred_llm_{args.model}.csv", f"pred_ext_{args.model}.csv"):
        path = RESULTS_DIR / fname
        if not path.exists():
            continue
        long = pd.read_csv(path, dtype={"subject": str})
        for arm, g in long.groupby("arm"):
            wide = g.pivot(index="subject", columns="target", values="pred")
            if set(test) <= set(wide.index):
                preds[arm] = wide.loc[test, [t for t in TARGET_COLS if t in wide.columns]]

    truth = df.loc[test, TARGET_COLS]
    idx = np.random.default_rng(SEED).integers(0, len(test), size=(N_BOOT, len(test)))

    def family_stats(name: str, fam_cols: list[str]) -> tuple[float, np.ndarray] | None:
        P = preds[name]
        if not set(fam_cols) <= set(P.columns):
            return None
        p, y = P[fam_cols].to_numpy(float), truth[fam_cols].to_numpy(float)
        return float(col_r(p, y).mean()), np.array([col_r(p[i], y[i]).mean() for i in idx])

    order = ["llm_demo", "llm_shuffled", "llm_neo", "llm_anchors", "llm_selfreport", "llm_selfreport_anchors",
             "llm_fewshot", "llm_card", "ridge_neo", "ridge_anchors", "ridge_selfreport",
             "ridge_selfreport_anchors"]
    stats = {(a, f): family_stats(a, cols) for a in order if a in preds
             for f, cols in (("self_report", SELF_COLS), ("behaviour", BEHAV_COLS))}

    print(f"\nModel: {args.model}   test subjects: {len(test)}   train pool: {len(train)}\n")
    print(f"{'arm':28s} {'self-report':>22s} {'behavior':>22s}")
    rows = []
    for a in order:
        if a not in preds:
            continue
        cells = []
        for f in ("self_report", "behaviour"):
            st = stats[(a, f)]
            if st is None:
                cells.append(f"{'given as input':>22s}")
                continue
            lo, hi = np.percentile(st[1], [2.5, 97.5])
            cells.append(f"{st[0]:8.3f} [{lo:5.2f},{hi:5.2f}]")
            rows.append({"arm": a, "family": f, "mean_r": st[0], "ci_lo": lo, "ci_hi": hi})
        print(f"{a:28s} {cells[0]:>22s} {cells[1]:>22s}")

    print("\nContrasts on behavior (95% bootstrap CI)")
    for a, b in [("llm_anchors", "llm_neo"), ("llm_selfreport", "llm_neo"), ("llm_selfreport_anchors", "llm_neo"),
                 ("llm_fewshot", "llm_neo"), ("llm_card", "llm_neo"), ("ridge_neo", "llm_card"),
                 ("ridge_neo", "llm_fewshot"), ("ridge_anchors", "llm_anchors")]:
        if (a, "behaviour") in stats and (b, "behaviour") in stats:
            sa, sb = stats[(a, "behaviour")], stats[(b, "behaviour")]
            lo, hi = np.percentile(sa[1] - sb[1], [2.5, 97.5])
            print(f"  {a + ' - ' + b:42s} {sa[0] - sb[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    pd.DataFrame(rows).round(3).to_csv(RESULTS_DIR / f"ext_summary_{args.model}.csv", index=False)
    per_target = pd.DataFrame({a: pd.Series(col_r(preds[a].to_numpy(float),
                                                  truth[preds[a].columns].to_numpy(float)),
                                            index=preds[a].columns) for a in order if a in preds})
    per_target.reindex(TARGET_COLS).round(3).to_csv(RESULTS_DIR / f"ext_per_target_{args.model}.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", default="claude-haiku-4-5")
    r.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    r.add_argument("--concurrency", type=int, default=8)
    p = sub.add_parser("probe")
    p.add_argument("--models", nargs="+", default=["claude-haiku-4-5", "claude-sonnet-5", "claude-opus-5"])
    a = sub.add_parser("analyze")
    a.add_argument("--model", default="claude-haiku-4-5")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    {"run": run, "probe": probe, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
