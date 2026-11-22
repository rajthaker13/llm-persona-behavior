"""
Does the brain result survive controlling for how well people did in the scanner?

Task activation maps partly reflect in-scanner performance. This asks whether
brain data predicts out-of-scanner behavior beyond the accuracy and reaction
times recorded during the scanned tasks themselves.

Development subjects only, 10-fold out-of-fold predictions.

Usage
-----
    python -m experiments.hcp_validation.confounds
"""

from __future__ import annotations

import h5py
import numpy as np
import pandas as pd

from .baselines import _LOW_DIM_ALPHAS, _TASK_ALPHAS, oof_incremental, oof_ridge
from .common import CSV_PATH, NEO_COLS, RESULTS_DIR, TARGETS, TARGET_COLS, demo_features, load_behaviour
from .confirm import TASK_H5
from .extensions import col_r

SEED = 0
N_BOOT = 2000
SCANNER = ["WM_Task_Acc", "WM_Task_Median_RT", "WM_Task_2bk_Acc", "WM_Task_0bk_Acc",
           "Language_Task_Acc", "Language_Task_Median_RT", "Language_Task_Math_Avg_Difficulty_Level",
           "Language_Task_Story_Avg_Difficulty_Level", "Relational_Task_Acc", "Relational_Task_Median_RT",
           "Emotion_Task_Acc", "Emotion_Task_Median_RT", "Social_Task_Perc_TOM", "Social_Task_Median_RT_TOM",
           "Gambling_Task_Perc_Larger", "Gambling_Task_Median_RT_Larger"]


def main() -> None:
    df = load_behaviour()
    extra = pd.read_csv(CSV_PATH, low_memory=False, usecols=["Subject"] + SCANNER)
    extra["Subject"] = extra["Subject"].astype(str)
    extra = extra.set_index("Subject")
    with h5py.File(TASK_H5, "r") as f:
        ids = [x.decode() for x in f["subject_ids"][:]]
        feats = f["features"][:]
    pos = {s: i for i, s in enumerate(ids)}
    dev = pd.read_csv(RESULTS_DIR / "task_decoded_n762.csv", dtype={"subject": str})["subject"]
    subjects = [s for s in dev if s in df.index and s in pos and extra.loc[s].notna().all()]
    print(f"development subjects with complete in-scanner performance: {len(subjects)}")

    X = feats[[pos[s] for s in subjects]]
    Y = df.loc[subjects, TARGET_COLS].to_numpy(float)
    scan = extra.loc[subjects, SCANNER].to_numpy(float)
    demo = demo_features(df.loc[subjects])
    neo = df.loc[subjects, NEO_COLS].to_numpy(float)
    fam = np.array([TARGETS[t][0] for t in TARGET_COLS])

    P = {
        "personality": oof_ridge(np.hstack([demo, neo]), Y, _LOW_DIM_ALPHAS),
        "scanner performance": oof_ridge(np.hstack([demo, scan]), Y, _LOW_DIM_ALPHAS),
        "brain": oof_ridge(X, Y, _TASK_ALPHAS),
        "scanner performance + brain": oof_incremental(np.hstack([demo, scan]), X, Y, _TASK_ALPHAS),
        "personality + scanner performance": oof_ridge(np.hstack([demo, neo, scan]), Y, _LOW_DIM_ALPHAS),
        "personality + scanner performance + brain":
            oof_incremental(np.hstack([demo, neo, scan]), X, Y, _TASK_ALPHAS),
    }
    idx = np.random.default_rng(SEED).integers(0, len(Y), size=(N_BOOT, len(Y)))
    boot = {a: np.stack([col_r(p[i], Y[i]) for i in idx]) for a, p in P.items()}
    point = {a: col_r(p, Y) for a, p in P.items()}
    rows = []
    print(f"\n{'information':44s} {'self-report':>22s} {'behavior':>22s}")
    for a in P:
        cells = []
        for f in ("self_report", "behaviour"):
            lo, hi = np.percentile(boot[a][:, fam == f].mean(1), [2.5, 97.5])
            cells.append(f"{point[a][fam == f].mean():6.3f} [{lo:5.2f},{hi:5.2f}]")
            rows.append({"arm": a, "family": f, "mean_r": point[a][fam == f].mean(), "ci_lo": lo, "ci_hi": hi})
        print(f"{a:44s} {cells[0]:>22s} {cells[1]:>22s}")
    print("\nContrasts on behavior")
    for a, b in (("scanner performance + brain", "scanner performance"),
                 ("personality + scanner performance + brain", "personality + scanner performance"),
                 ("brain", "scanner performance")):
        d = (boot[a] - boot[b])[:, fam == "behaviour"].mean(1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        m = (point[a] - point[b])[fam == "behaviour"].mean()
        print(f"  {a} - {b}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        rows.append({"arm": f"{a} - {b}", "family": "behaviour", "mean_r": m, "ci_lo": lo, "ci_hi": hi})
    per = pd.DataFrame(point, index=TARGET_COLS)[fam == "behaviour"].round(2)
    print("\n" + per.to_string())
    pd.DataFrame(rows).round(3).to_csv(RESULTS_DIR / "confounds_summary.csv", index=False)
    per.to_csv(RESULTS_DIR / "confounds_per_measure.csv")


if __name__ == "__main__":
    main()
