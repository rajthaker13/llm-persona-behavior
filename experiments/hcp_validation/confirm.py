"""
Sealed confirmation of the brain-to-language result.

Every design decision (measures, anchors, task maps as the brain input, prompt
wording, ridge settings) was made while looking only at the 762 development
subjects listed in results/task_decoded_n762.csv. The remaining subjects with
complete task maps were downloaded afterwards and are scored here once.

Everything is fitted on development subjects and applied to sealed subjects:
the trained models, and the brain decoder that produces each sealed person's
text profile.

Pre-specified tests, on mean r across the 11 behavior measures:
  1. trained model: brain task maps > personality
  2. LLM: own brain-decoded profile > another person's brain-decoded profile
  3. LLM: brain-decoded profile > measured personality

Usage
-----
    python -m experiments.hcp_validation.confirm --models claude-haiku-4-5 claude-sonnet-5
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib

import h5py
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from .baselines import _LOW_DIM_ALPHAS, _TASK_ALPHAS
from .common import (ANCHOR_COLS, NEO_COLS, RESULTS_DIR, ROOT, TARGETS, TARGET_COLS,
                     demo_features, load_behaviour, percentile_rank)
from .extensions import col_r
from .llm_arms import SYSTEM, build_prompt, predict_all

SEED = 0
N_BOOT = 2000
TASK_H5 = ROOT / "data" / "hcp" / "HCP_task_maps_Schaefer400.h5"
FAM = np.array([TARGETS[t][0] for t in TARGET_COLS])


def fit_predict(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray, alphas: np.ndarray):
    sx = StandardScaler().fit(Xtr)
    model = RidgeCV(alphas=alphas, alpha_per_target=True).fit(sx.transform(Xtr), Ytr)
    return model.predict(sx.transform(Xte)), model.predict(sx.transform(Xtr))


def report(P: dict[str, np.ndarray], Y: np.ndarray, contrasts: list[tuple[str, str]], title: str) -> list[dict]:
    idx = np.random.default_rng(SEED).integers(0, len(Y), size=(N_BOOT, len(Y)))
    boot = {a: np.stack([col_r(p[i], Y[i]) for i in idx]) for a, p in P.items()}
    point = {a: col_r(p, Y) for a, p in P.items()}
    rows = []
    print(f"\n{title}   sealed n={len(Y)}")
    print(f"{'arm':30s} {'self-report':>24s} {'behavior':>24s}")
    for a in P:
        cells = []
        for f in ("self_report", "behaviour"):
            lo, hi = np.percentile(boot[a][:, FAM == f].mean(1), [2.5, 97.5])
            m = point[a][FAM == f].mean()
            cells.append(f"{m:7.3f} [{lo:5.2f},{hi:5.2f}]")
            rows.append({"set": title, "arm": a, "family": f, "mean_r": m, "ci_lo": lo, "ci_hi": hi})
        print(f"{a:30s} {cells[0]:>24s} {cells[1]:>24s}")
    for a, b in contrasts:
        d = (boot[a] - boot[b])[:, FAM == "behaviour"].mean(1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        m = (point[a] - point[b])[FAM == "behaviour"].mean()
        print(f"  behavior: {a} - {b} = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        rows.append({"set": title, "arm": f"{a} - {b}", "family": "behaviour", "mean_r": m, "ci_lo": lo, "ci_hi": hi})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")

    df = load_behaviour()
    with h5py.File(TASK_H5, "r") as f:
        ids = [x.decode() for x in f["subject_ids"][:]]
        feats = f["features"][:]
    pos = {s: i for i, s in enumerate(ids)}
    dev_list = pd.read_csv(RESULTS_DIR / "task_decoded_n762.csv", dtype={"subject": str})["subject"]
    dev = [s for s in dev_list if s in df.index and s in pos]
    sealed = [s for s in ids if s in df.index and s not in set(dev_list)]
    print(f"development n={len(dev)}   sealed n={len(sealed)}")

    Xd, Xs = feats[[pos[s] for s in dev]], feats[[pos[s] for s in sealed]]
    Yd, Ys = df.loc[dev, TARGET_COLS].to_numpy(float), df.loc[sealed, TARGET_COLS].to_numpy(float)
    base_d = np.hstack([demo_features(df.loc[dev]), df.loc[dev, NEO_COLS].to_numpy(float)])
    base_s = np.hstack([demo_features(df.loc[sealed]), df.loc[sealed, NEO_COLS].to_numpy(float)])

    # ── Trained models, fitted on development subjects only ───────────────────
    P = {}
    P["ridge_demo"], _ = fit_predict(demo_features(df.loc[dev]), Yd, demo_features(df.loc[sealed]), _LOW_DIM_ALPHAS)
    P["ridge_demo_neo"], base_fit = fit_predict(base_d, Yd, base_s, _LOW_DIM_ALPHAS)
    P["ridge_task"], _ = fit_predict(Xd, Yd, Xs, _TASK_ALPHAS)
    resid, _ = fit_predict(Xd, Yd - base_fit, Xs, _TASK_ALPHAS)
    P["ridge_demo_neo_plus_task"] = P["ridge_demo_neo"] + resid
    rows = report(P, Ys, [("ridge_task", "ridge_demo_neo"), ("ridge_demo_neo_plus_task", "ridge_demo_neo")],
                  "Trained models")

    # ── Brain -> text profile for sealed people, decoder fitted on development ─
    cols = NEO_COLS + ANCHOR_COLS
    decoded, _ = fit_predict(Xd, df.loc[dev, cols].to_numpy(float), Xs, _TASK_ALPHAS)
    dec = pd.DataFrame(decoded, index=pd.Index(sealed, name="subject"), columns=cols)
    dec.to_csv(RESULTS_DIR / "task_decoded_sealed.csv")
    for i, c in enumerate(cols):
        print(f"  decoder on sealed people, {c}: r = {np.corrcoef(decoded[:, i], df.loc[sealed, c])[0, 1]:+.3f}")
    dec = percentile_rank(dec)
    shuf = dec.iloc[np.random.default_rng(SEED).permutation(len(dec))].set_axis(dec.index)
    neo = percentile_rank(df[NEO_COLS])

    arms = {
        "llm_neo": (neo, None),
        "llm_task_profile": (dec[NEO_COLS], dec[ANCHOR_COLS]),
        "llm_task_profile_shuffled": (shuf[NEO_COLS], shuf[ANCHOR_COLS]),
    }
    for model in args.models:
        L = {}
        for arm, (traits, anchors) in arms.items():
            print(f"{arm} on {model}", flush=True)
            prompts, key_of = {}, {}
            for s in sealed:
                p = build_prompt(df.at[s, "Gender"], df.at[s, "Age"], traits.loc[s],
                                 None if anchors is None else anchors.loc[s])
                k = hashlib.sha256(f"{model}\n{SYSTEM}\n{p}".encode()).hexdigest()
                prompts[k], key_of[s] = p, k
            preds = asyncio.run(predict_all(prompts, model, args.concurrency))
            L[arm] = pd.DataFrame({s: preds[key_of[s]] for s in sealed if key_of[s] in preds}).T
        keep = sorted(set.intersection(*(set(a.index) for a in L.values())))
        order = [sealed.index(s) for s in keep]
        rows += report({a: w.loc[keep, TARGET_COLS].to_numpy(float) for a, w in L.items()}, Ys[order],
                       [("llm_task_profile", "llm_task_profile_shuffled"), ("llm_task_profile", "llm_neo")],
                       f"LLM {model}")

    pd.DataFrame(rows).round(3).to_csv(RESULTS_DIR / "confirmation.csv", index=False)


if __name__ == "__main__":
    main()
