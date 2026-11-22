"""
Three analyses reported in the paper whose original runs were not saved as scripts.
Re-implemented from the run log and checked against it on 2026-11-22 (all three reproduce
the logged numbers exactly).

    python -m experiments.hcp_validation.supplementary patience   # Section 5.4, decision signal
    python -m experiments.hcp_validation.supplementary rest       # Section 5.4, resting-state control
    python -m experiments.hcp_validation.supplementary llm        # Section 5.4, LLM profile vs performance

Development subjects only (results/task_decoded_n762.csv, written by the earlier pipeline steps).
"""

from __future__ import annotations

import argparse

import h5py
import numpy as np
import pandas as pd

from .baselines import _FC_ALPHAS, _LOW_DIM_ALPHAS, _TASK_ALPHAS, oof_incremental, oof_ridge
from .common import CSV_PATH, NEO_COLS, RESULTS_DIR, ROOT, TARGETS, TARGET_COLS, demo_features, load_behaviour, load_fc
from .confirm import TASK_H5
from .confounds import SCANNER
from .extensions import col_r

SEED, N_BOOT = 0, 2000
FAM = np.array([TARGETS[t][0] for t in TARGET_COLS])
BEH = FAM == "behaviour"


def _scanner(extra_cols: list[str] = ()) -> pd.DataFrame:
    extra = pd.read_csv(CSV_PATH, low_memory=False, usecols=["Subject", *SCANNER, *extra_cols])
    extra["Subject"] = extra["Subject"].astype(str)
    return extra.set_index("Subject")


def _dev() -> pd.Series:
    return pd.read_csv(RESULTS_DIR / "task_decoded_n762.csv", dtype={"subject": str})["subject"]


def _gain(P1: np.ndarray, P0: np.ndarray, Y: np.ndarray, cols: np.ndarray) -> tuple[float, float, float]:
    idx = np.random.default_rng(SEED).integers(0, len(Y), size=(N_BOOT, len(Y)))
    d = np.array([(col_r(P1[i], Y[i]) - col_r(P0[i], Y[i]))[cols].mean() for i in idx])
    m = (col_r(P1, Y) - col_r(P0, Y))[cols].mean()
    lo, hi = np.percentile(d, [2.5, 97.5])
    return m, lo, hi


def patience(_: argparse.Namespace) -> None:
    """Do task maps predict delay discounting beyond demographics, Big Five, in-scanner performance and cognition?"""
    df = load_behaviour()
    extra = _scanner(["CogTotalComp_Unadj"])
    with h5py.File(TASK_H5, "r") as f:
        ids = [x.decode() for x in f["subject_ids"][:]]
        feats = f["features"][:]
    pos = {s: i for i, s in enumerate(ids)}
    T = ["DDisc_AUC_40K", "DDisc_AUC_200"]
    subs = [s for s in _dev() if s in df.index and s in pos and extra.loc[s].notna().all() and df.loc[s, T].notna().all()]
    Y = df.loc[subs, T].to_numpy(float)
    base = np.hstack([demo_features(df.loc[subs]), df.loc[subs, NEO_COLS].to_numpy(float),
                      extra.loc[subs, [*SCANNER, "CogTotalComp_Unadj"]].to_numpy(float)])
    X = feats[[pos[s] for s in subs]]
    P0, P1 = oof_ridge(base, Y, _LOW_DIM_ALPHAS), oof_incremental(base, X, Y, _TASK_ALPHAS)
    print(f"n={len(subs)}")
    for j, t in enumerate(T):
        m, lo, hi = _gain(P1, P0, Y, np.array([k == j for k in range(len(T))]))
        print(f"{t}: base {col_r(P0, Y)[j]:.3f}  base+maps {col_r(P1, Y)[j]:.3f}  gain {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")


def rest(_: argparse.Namespace) -> None:
    """Resting-state connectivity at full size, and what it adds beyond in-scanner performance."""
    df = load_behaviour()
    extra = _scanner()
    ids, X = load_fc(ROOT / "data" / "hcp" / "HCP_FC_Schaefer400_7Net.h5")
    pos = {s: i for i, s in enumerate(ids)}
    subs = [s for s in _dev() if s in df.index and s in pos and extra.loc[s].notna().all()]
    Y = df.loc[subs, TARGET_COLS].to_numpy(float)
    demo, neo = demo_features(df.loc[subs]), df.loc[subs, NEO_COLS].to_numpy(float)
    scan, F = extra.loc[subs, SCANNER].to_numpy(float), X[[pos[s] for s in subs]]
    P = {"personality": oof_ridge(np.hstack([demo, neo]), Y, _LOW_DIM_ALPHAS),
         "in-scanner performance": oof_ridge(np.hstack([demo, scan]), Y, _LOW_DIM_ALPHAS),
         "resting connectivity": oof_ridge(F, Y, _FC_ALPHAS),
         "performance + resting": oof_incremental(np.hstack([demo, scan]), F, Y, _FC_ALPHAS)}
    print(f"n={len(subs)}")
    for a, p in P.items():
        r = col_r(p, Y)
        print(f"{a:26s} self-report {r[~BEH].mean():.3f}  behavior {r[BEH].mean():.3f}")
    m, lo, hi = _gain(P["performance + resting"], P["in-scanner performance"], Y, BEH)
    print(f"resting beyond performance, behavior: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")


def llm(_: argparse.Namespace) -> None:
    """Qwen 2.5 32B brain-profile predictions vs in-scanner performance (development subjects)."""
    df = load_behaviour()
    extra = _scanner()
    q = pd.read_csv(RESULTS_DIR / "pred_llm_qwen2.5-32b.csv", dtype={"subject": str})
    q = q[q.arm == "llm_task_profile"].pivot(index="subject", columns="target", values="pred")
    subs = [s for s in _dev() if s in df.index and s in q.index and extra.loc[s].notna().all()
            and q.loc[s, TARGET_COLS].notna().all()]
    Y = df.loc[subs, TARGET_COLS].to_numpy(float)
    base = np.hstack([demo_features(df.loc[subs]), extra.loc[subs, SCANNER].to_numpy(float)])
    L = q.loc[subs, TARGET_COLS].to_numpy(float)
    P0 = oof_ridge(base, Y, _LOW_DIM_ALPHAS)
    own = np.zeros_like(Y)
    for j in range(Y.shape[1]):  # each outcome may use only the model's prediction for that outcome
        own[:, j] = oof_ridge(np.hstack([base, L[:, [j]]]), Y[:, [j]], _LOW_DIM_ALPHAS)[:, 0]
    joint = oof_ridge(np.hstack([base, L]), Y, _LOW_DIM_ALPHAS)  # all of the model's predictions together
    print(f"n={len(subs)}  LLM alone {col_r(L, Y)[BEH].mean():.3f}  performance {col_r(P0, Y)[BEH].mean():.3f}")
    for name, P1 in (("own prediction per outcome", own), ("all predictions", joint)):
        m, lo, hi = _gain(P1, P0, Y, BEH)
        print(f"performance + LLM ({name}): {col_r(P1, Y)[BEH].mean():.3f}, gain {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("patience", "rest", "llm"):
        sub.add_parser(name)
    args = ap.parse_args()
    {"patience": patience, "rest": rest, "llm": llm}[args.cmd](args)


if __name__ == "__main__":
    main()
