"""
Supervised, cross-validated baselines. No LLM, no API cost.

These give the ceiling for how much each information source can say about a
target, and produce the out-of-fold FC-decoded Big Five used by the LLM arm.

Usage
-----
    python -m experiments.hcp_validation.baselines [--fc-h5 data/hcp/HCP_FC_test.h5]

Without --fc-h5 only the demographics and NEO baselines are run (all subjects).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from .common import (ANCHOR_COLS, NEO_COLS, RESULTS_DIR, TARGET_COLS, demo_features,
                     load_behaviour, load_fc)

SEED = 0
_LOW_DIM_ALPHAS = np.logspace(-2, 3, 11)
_FC_ALPHAS = np.logspace(2, 6, 9)
_TASK_ALPHAS = np.logspace(1, 6, 11)


def oof_ridge(X: np.ndarray, Y: np.ndarray, alphas: np.ndarray, n_splits: int = 10) -> np.ndarray:
    """Out-of-fold ridge predictions; scaling and alpha selection inside each fold."""
    kf = KFold(n_splits=min(n_splits, len(X)), shuffle=True, random_state=SEED)
    pred = np.zeros_like(Y, dtype=np.float64)
    for tr, te in kf.split(X):
        sx = StandardScaler().fit(X[tr])
        model = RidgeCV(alphas=alphas, alpha_per_target=True).fit(sx.transform(X[tr]), Y[tr])
        pred[te] = model.predict(sx.transform(X[te])).reshape(len(te), -1)
    return pred


def oof_incremental(X_base: np.ndarray, X_fc: np.ndarray, Y: np.ndarray,
                    alphas: np.ndarray = _FC_ALPHAS, n_splits: int = 10) -> np.ndarray:
    """Base model plus FC fitted to the base model's training residuals."""
    kf = KFold(n_splits=min(n_splits, len(Y)), shuffle=True, random_state=SEED)
    pred = np.zeros_like(Y, dtype=np.float64)
    for tr, te in kf.split(X_base):
        sb = StandardScaler().fit(X_base[tr])
        base = RidgeCV(alphas=_LOW_DIM_ALPHAS, alpha_per_target=True).fit(sb.transform(X_base[tr]), Y[tr])
        resid = Y[tr] - base.predict(sb.transform(X_base[tr])).reshape(len(tr), -1)
        sf = StandardScaler().fit(X_fc[tr])
        fc = RidgeCV(alphas=alphas, alpha_per_target=True).fit(sf.transform(X_fc[tr]), resid)
        pred[te] = (base.predict(sb.transform(X_base[te])).reshape(len(te), -1)
                    + fc.predict(sf.transform(X_fc[te])).reshape(len(te), -1))
    return pred


def _long(pred: np.ndarray, subjects: list[str], arm: str, cols: list[str]) -> pd.DataFrame:
    wide = pd.DataFrame(pred, index=pd.Index(subjects, name="subject"), columns=cols)
    out = wide.reset_index().melt(id_vars="subject", var_name="target", value_name="pred")
    out["arm"] = arm
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fc-h5", type=Path, default=None)
    ap.add_argument("--task-h5", type=Path, default=None)
    args = ap.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_behaviour()
    subjects = df.index.tolist()
    Y = df[TARGET_COLS].to_numpy(float)
    demo = demo_features(df)
    neo = df[NEO_COLS].to_numpy(float)

    frames = [
        _long(oof_ridge(demo, Y, _LOW_DIM_ALPHAS), subjects, "ridge_demo", TARGET_COLS),
        _long(oof_ridge(np.hstack([demo, neo]), Y, _LOW_DIM_ALPHAS), subjects, "ridge_demo_neo", TARGET_COLS),
    ]
    print(f"Demographics / NEO baselines: n={len(subjects)}")

    def brain_block(name: str, ids: list[str], X: np.ndarray, alphas: np.ndarray) -> None:
        keep = [s for s in ids if s in df.index]
        pos = {s: i for i, s in enumerate(ids)}
        Xk = X[[pos[s] for s in keep]]
        sub = df.loc[keep]
        Yb = sub[TARGET_COLS].to_numpy(float)
        base = np.hstack([demo_features(sub), sub[NEO_COLS].to_numpy(float)])
        print(f"{name} baselines: n={len(keep)}, {Xk.shape[1]} features")
        frames.extend([
            _long(oof_ridge(Xk, Yb, alphas), keep, f"ridge_{name}", TARGET_COLS),
            _long(oof_incremental(base, Xk, Yb, alphas), keep, f"ridge_demo_neo_plus_{name}", TARGET_COLS),
        ])
        # Out-of-fold brain -> Big Five and anchors. This is all the LLM brain arms see.
        cols = NEO_COLS + ANCHOR_COLS
        decoded = oof_ridge(Xk, sub[cols].to_numpy(float), alphas)
        dec = pd.DataFrame(decoded, index=pd.Index(keep, name="subject"), columns=cols)
        dec.to_csv(RESULTS_DIR / f"{name}_decoded.csv")
        for i, c in enumerate(cols):
            r = np.corrcoef(decoded[:, i], sub[c].to_numpy(float))[0, 1]
            print(f"  {name} -> {c}: out-of-fold r = {r:+.3f}")

    if args.fc_h5:
        brain_block("fc", *load_fc(args.fc_h5), _FC_ALPHAS)
    if args.task_h5:
        with h5py.File(args.task_h5, "r") as f:
            ids = [x.decode() for x in f["subject_ids"][:]]
            feats = f["features"][:]
        brain_block("task", ids, feats, _TASK_ALPHAS)

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(RESULTS_DIR / "pred_baselines.csv", index=False)
    print(f"Wrote {RESULTS_DIR / 'pred_baselines.csv'}")


if __name__ == "__main__":
    main()
