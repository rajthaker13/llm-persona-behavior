"""
Independent replication on the Basel-Berlin Risk Study (Frey et al. 2017; OSF rce7g).

Same design as the HCP personality arms, on different people, in a different
country, with different measures: does an LLM given someone's Big Five predict
what they say about themselves better than what they do in tasks?

Usage
-----
    python -m experiments.hcp_validation.bbrs run --model claude-haiku-4-5 --sample 800
    python -m experiments.hcp_validation.bbrs analyze --model claude-haiku-4-5
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from .baselines import _LOW_DIM_ALPHAS, oof_ridge
from .common import RESULTS_DIR, ROOT, percentile_rank
from .extensions import col_r
from .llm_arms import predict_all

SEED = 0
N_BOOT = 2000
DATA = ROOT / "data" / "bbrs"
NEO = {"NEO_O": "Openness", "NEO_C": "Conscientiousness", "NEO_E": "Extraversion",
       "NEO_A": "Agreeableness", "NEO_N": "Neuroticism"}

TARGETS: dict[str, tuple[str, str]] = {
    "SOEP":    ("self_report", "Self-rated general willingness to take risks"),
    "SOEPdri": ("self_report", "Self-rated willingness to take risks while driving"),
    "SOEPfin": ("self_report", "Self-rated willingness to take risks in financial matters"),
    "SOEPrec": ("self_report", "Self-rated willingness to take risks in leisure and sport"),
    "SOEPocc": ("self_report", "Self-rated willingness to take risks in their occupation"),
    "SOEPhea": ("self_report", "Self-rated willingness to take risks with their health"),
    "SOEPsoc": ("self_report", "Self-rated willingness to take risks in trusting other people"),
    "Dgam":    ("self_report", "Self-rated likelihood of engaging in risky gambling activities"),
    "Dinv":    ("self_report", "Self-rated likelihood of making risky investments"),
    "Dhea":    ("self_report", "Self-rated likelihood of health and safety risks"),
    "Drec":    ("self_report", "Self-rated likelihood of risky recreational activities"),
    "Deth":    ("self_report", "Self-rated likelihood of ethically questionable risks"),
    "Dsoc":    ("self_report", "Self-rated likelihood of taking social risks, such as disagreeing with authority"),
    "BIS":     ("self_report", "Self-reported impulsiveness (Barratt Impulsiveness Scale)"),
    "SSSV":    ("self_report", "Self-reported sensation seeking"),
    "STAI_trait": ("self_report", "Self-reported trait anxiety"),
    "AUDIT":   ("self_report", "Self-reported alcohol use and related problems"),
    "FTND":    ("self_report", "Self-reported smoking and nicotine dependence"),
    "BART":    ("behaviour", "Balloon task: how far they inflate virtual balloons for money before stopping, "
                             "where each pump risks a burst"),
    "CCT":     ("behaviour", "Card task: how many cards they turn over for gains when any card could be a "
                             "loss card that ends the round"),
    "DFE_R":   ("behaviour", "Proportion of risky options chosen when learning the odds by sampling outcomes"),
    "DFE_samples": ("behaviour", "How many samples they draw to explore options before committing to a choice"),
    "DFD_R":   ("behaviour", "Proportion of risky options chosen between gambles with stated odds"),
    "LOT_R":   ("behaviour", "Proportion of risky options chosen between pairs of monetary lotteries"),
    "MPL_R":   ("behaviour", "Number of risky choices in a list of paired lotteries with increasing odds"),
    "MT":      ("behaviour", "Risk taking when drawing from urns of marbles with known or unknown odds"),
    "VRTTT":   ("behaviour", "Driving videos: how long they wait before judging an overtaking or crossing "
                             "manoeuvre too dangerous to attempt"),
    "WMC":     ("behaviour", "Working memory capacity across several memory span tasks"),
    "NUM":     ("behaviour", "Numeracy: correct answers on a short test of probability and arithmetic problems"),
}
TARGET_COLS = list(TARGETS)

# Prompt text is kept exactly as run (British spelling); it is hashed into the cache keys.
SYSTEM = (
    "You estimate psychological and behavioural measurements for one real participant in the "
    "Basel-Berlin Risk Study: about 1,500 adults aged 20 to 36, mostly university students, tested in "
    "Basel, Switzerland and Berlin, Germany. You are told what is known about the participant. For "
    "each measure, estimate the participant's percentile rank within that study sample, where 0 is "
    "the lowest score in the sample, 50 is the median and 100 is the highest. Move away from 50 only "
    "as far as the information about this participant justifies. Respond with a single JSON object "
    "mapping every measure key to a number, and nothing else."
)


def load() -> pd.DataFrame:
    def read(path: str, cols: dict[str, str]) -> pd.DataFrame:
        return pd.read_csv(DATA / path).set_index("partid")[list(cols)].rename(columns=cols)

    quest_cols = [c for c in TARGET_COLS if c not in ("STAI_trait",) and TARGETS[c][0] == "self_report"]
    parts = [
        read("participants/participants.csv", {"sex": "sex", "age": "age", "location": "location"}),
        read("perso/perso.csv", {**{k: k for k in NEO}, "STAI_trait": "STAI_trait"}),
        read("quest/quest_scores.csv", {**{c: c for c in quest_cols}, "NUM": "NUM"}),
        read("bart/bart.csv", {"pumps_adj": "BART"}),
        read("cct/cct_overt.csv", {"CCTncards": "CCT"}),
        read("dfe/dfe_perpers.csv", {"R": "DFE_R", "samples": "DFE_samples"}),
        read("dfd/dfd_perpers.csv", {"R": "DFD_R"}),
        read("lotteries/lotteriesOvert.csv", {"R": "LOT_R"}),
        read("mpl/mplBehavior.csv", {"R": "MPL_R"}),
        read("mt/mt.csv", {"MTr": "MT"}),
        read("vrttt/vrttt.csv", {"raw": "VRTTT"}),
        read("wmc/wmc.csv", {"WMC": "WMC"}),
    ]
    df = pd.concat(parts, axis=1).dropna()
    df.index = df.index.astype(str)
    return df


def demo_features(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([(df["sex"] == "female").astype(float), df["age"].astype(float),
                            (df["location"] == "Berlin").astype(float)])


def build_prompt(row: pd.Series, traits: pd.Series | None) -> str:
    lines = ["Participant", f"- Gender: {row['sex']}", f"- Age: {int(row['age'])}",
             f"- Tested in: {row['location']}"]
    if traits is not None:
        lines.append("- Big Five personality, as percentile rank within the study sample:")
        lines += [f"    {name}: {int(traits[col])}" for col, name in NEO.items()]
    lines += ["", "Measures to estimate (higher percentile = more of what is described)"]
    lines += [f"- {key}: {desc}" for key, (_, desc) in TARGETS.items()]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> None:
    df = load()
    neo = percentile_rank(df[list(NEO)])
    rng = np.random.default_rng(SEED)
    shuffled = neo.iloc[rng.permutation(len(neo))].set_axis(neo.index)
    pick = np.random.default_rng(SEED + 1).choice(len(df), min(args.sample, len(df)), replace=False)
    subjects = [df.index[i] for i in sorted(pick)]

    rows = []
    for arm, traits in (("demo", None), ("neo", neo), ("shuffled", shuffled)):
        print(f"BBRS arm '{arm}' on {args.model}: {len(subjects)} subjects", flush=True)
        prompts, key_of = {}, {}
        for s in subjects:
            p = build_prompt(df.loc[s], None if traits is None else traits.loc[s])
            k = hashlib.sha256(f"{args.model}\n{SYSTEM}\n{p}".encode()).hexdigest()
            prompts[k], key_of[s] = p, k
        preds = asyncio.run(predict_all(prompts, args.model, args.concurrency,
                                        targets=TARGET_COLS, system_base=SYSTEM))
        rows += [{"subject": s, "target": t, "pred": preds[key_of[s]][t], "arm": f"llm_{arm}"}
                 for s in subjects if key_of[s] in preds for t in TARGET_COLS]
    path = RESULTS_DIR / f"bbrs_pred_{args.model}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Wrote {path}")


def analyze(args: argparse.Namespace) -> None:
    df = load()
    Y = df[TARGET_COLS].to_numpy(float)
    demo = demo_features(df)
    ridge = {
        "ridge_demo": oof_ridge(demo, Y, _LOW_DIM_ALPHAS),
        "ridge_demo_neo": oof_ridge(np.hstack([demo, df[list(NEO)].to_numpy(float)]), Y, _LOW_DIM_ALPHAS),
    }
    long = pd.read_csv(RESULTS_DIR / f"bbrs_pred_{args.model}.csv", dtype={"subject": str})
    wide = {a: g.pivot(index="subject", columns="target", values="pred")[TARGET_COLS].dropna()
            for a, g in long.groupby("arm")}
    common = sorted(set.intersection(*(set(w.index) for w in wide.values())))
    pos = [df.index.get_loc(s) for s in common]
    P = {a: w.loc[common].to_numpy(float) for a, w in wide.items()} | {a: p[pos] for a, p in ridge.items()}
    Yc = Y[pos]

    fam = np.array([TARGETS[t][0] for t in TARGET_COLS])
    idx = np.random.default_rng(SEED).integers(0, len(common), size=(N_BOOT, len(common)))
    boot = {a: np.stack([col_r(p[i], Yc[i]) for i in idx]) for a, p in P.items()}
    point = {a: col_r(p, Yc) for a, p in P.items()}

    print(f"\nBasel-Berlin Risk Study   model: {args.model}   n={len(common)} (ridge trained on n={len(df)})\n")
    print(f"{'arm':18s} {'self-report':>24s} {'behavior':>24s}")
    for a in ("ridge_demo", "ridge_demo_neo", "llm_demo", "llm_shuffled", "llm_neo"):
        cells = []
        for f in ("self_report", "behaviour"):
            lo, hi = np.percentile(boot[a][:, fam == f].mean(1), [2.5, 97.5])
            cells.append(f"{point[a][fam == f].mean():7.3f} [{lo:5.2f},{hi:5.2f}]")
        print(f"{a:18s} {cells[0]:>24s} {cells[1]:>24s}")

    print("\nContrasts (95% bootstrap CI)")
    for a, b in (("llm_neo", "llm_shuffled"), ("llm_neo", "llm_demo"), ("ridge_demo_neo", "llm_neo"),
                 ("ridge_demo_neo", "ridge_demo")):
        for f in ("self_report", "behaviour"):
            d = (boot[a] - boot[b])[:, fam == f].mean(1)
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"  {a + ' - ' + b:32s} {f:12s} {(point[a] - point[b])[fam == f].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")

    print("\nShare of the trained-model ceiling captured by the LLM with personality")
    for f in ("self_report", "behaviour"):
        ratio = boot["llm_neo"][:, fam == f].mean(1) / boot["ridge_demo_neo"][:, fam == f].mean(1)
        lo, hi = np.percentile(ratio, [2.5, 97.5])
        share = point["llm_neo"][fam == f].mean() / point["ridge_demo_neo"][fam == f].mean()
        print(f"  {f:12s} {share:5.0%} [{lo:.0%}, {hi:.0%}]")

    per_target = pd.DataFrame(point, index=TARGET_COLS).round(3)
    per_target.insert(0, "family", fam)
    per_target.to_csv(RESULTS_DIR / f"bbrs_per_target_{args.model}.csv")
    print("\n" + per_target.to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", default="claude-haiku-4-5")
    r.add_argument("--sample", type=int, default=800)
    r.add_argument("--concurrency", type=int, default=8)
    a = sub.add_parser("analyze")
    a.add_argument("--model", default="claude-haiku-4-5")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    {"run": run, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
