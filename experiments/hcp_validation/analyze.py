"""
Score every arm against the real subjects.

Metric: Pearson r between predicted and observed score across subjects, per
target. Confidence intervals and arm-vs-arm differences come from a paired
bootstrap over subjects, on the subjects common to all compared arms.

Usage
-----
    python -m experiments.hcp_validation.analyze [--arms llm_demo llm_neo ...]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .common import RESULTS_DIR, TARGETS, TARGET_COLS, load_behaviour

N_BOOT = 2000
SEED = 0


def _col_r(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Column-wise Pearson r; 0 where a prediction column is constant."""
    Pc, Yc = P - P.mean(0), Y - Y.mean(0)
    denom = np.sqrt((Pc ** 2).sum(0) * (Yc ** 2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (Pc * Yc).sum(0) / denom, 0.0)


def _family_means(r: np.ndarray) -> dict[str, float]:
    fam = np.array([TARGETS[t][0] for t in TARGET_COLS])
    return {f: float(r[fam == f].mean()) for f in ("self_report", "behaviour")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--model", default="claude-haiku-4-5")
    args = ap.parse_args()

    frames = [pd.read_csv(p, dtype={"subject": str})
              for p in (RESULTS_DIR / "pred_baselines.csv", RESULTS_DIR / f"pred_llm_{args.model}.csv") if p.exists()]
    pred = pd.concat(frames, ignore_index=True)
    arms = args.arms or list(pred["arm"].unique())
    wide = {a: pred[pred["arm"] == a].pivot(index="subject", columns="target", values="pred")[TARGET_COLS].dropna()
            for a in arms}

    common = sorted(set.intersection(*(set(w.index) for w in wide.values())))
    Y = load_behaviour().loc[common, TARGET_COLS].to_numpy(float)
    P = {a: w.loc[common].to_numpy(float) for a, w in wide.items()}
    n = len(common)
    print(f"\nSubjects common to all arms: n={n}\nArms: {', '.join(arms)}\n")

    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    point = {a: _col_r(P[a], Y) for a in arms}
    boot = {a: np.stack([_col_r(P[a][i], Y[i]) for i in idx]) for a in arms}

    per_target = pd.DataFrame(point, index=TARGET_COLS).round(3)
    per_target.insert(0, "family", [TARGETS[t][0] for t in TARGET_COLS])
    print("Pearson r per target\n" + per_target.to_string() + "\n")

    fam = np.array([TARGETS[t][0] for t in TARGET_COLS])
    rows = []
    for a in arms:
        for f in ("self_report", "behaviour"):
            b = boot[a][:, fam == f].mean(1)
            rows.append({"arm": a, "family": f, "mean_r": _family_means(point[a])[f],
                         "ci_lo": np.percentile(b, 2.5), "ci_hi": np.percentile(b, 97.5)})
    summary = pd.DataFrame(rows).round(3)
    print("Mean r by target family (95% bootstrap CI)\n" + summary.to_string(index=False) + "\n")

    contrasts = [("llm_neo", "llm_demo"), ("llm_neo", "llm_shuffled"),
                 ("llm_fc_neo", "llm_shuffled"), ("llm_fc_profile", "llm_fc_profile_shuffled"),
                 ("llm_fc_profile", "llm_neo"), ("llm_neo_fc_profile", "llm_neo"),
                 ("ridge_demo_neo", "ridge_demo"), ("ridge_fc", "ridge_demo"),
                 ("ridge_demo_neo_plus_fc", "ridge_demo_neo"),
                 ("ridge_task", "ridge_demo"), ("ridge_task", "ridge_demo_neo"),
                 ("ridge_demo_neo_plus_task", "ridge_demo_neo"),
                 ("llm_task_neo", "llm_shuffled"), ("llm_task_profile", "llm_task_profile_shuffled"),
                 ("llm_task_profile", "llm_neo"), ("llm_neo_task_profile", "llm_neo"), ("ridge_demo_neo", "llm_neo")]
    rows = []
    for a, b in contrasts:
        if a in arms and b in arms:
            for f in ("self_report", "behaviour"):
                d = (boot[a] - boot[b])[:, fam == f].mean(1)
                rows.append({"contrast": f"{a} - {b}", "family": f,
                             "delta_r": _family_means(point[a])[f] - _family_means(point[b])[f],
                             "ci_lo": np.percentile(d, 2.5), "ci_hi": np.percentile(d, 97.5)})
    diffs = pd.DataFrame(rows).round(3)
    if len(diffs):
        print("Paired contrasts (95% bootstrap CI; interval excluding 0 = reliable difference)\n"
              + diffs.to_string(index=False) + "\n")

    tag = f"{args.model}_n{n}"
    per_target.to_csv(RESULTS_DIR / f"r_per_target_{tag}.csv")
    summary.to_csv(RESULTS_DIR / f"summary_{tag}.csv", index=False)
    diffs.to_csv(RESULTS_DIR / f"contrasts_{tag}.csv", index=False)
    print(f"Saved tables to {RESULTS_DIR} (suffix {tag})")


if __name__ == "__main__":
    main()
