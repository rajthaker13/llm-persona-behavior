"""
Version-1 adapter (brain tokens only, no text profile), cross-fitted over the 762
development subjects with the same 5 folds as adapter2. Tests whether the
version-1 patience-for-money result holds with every person tested once.

Usage
-----
    python -m experiments.hcp_validation.adapter1cv run
    python -m experiments.hcp_validation.adapter1cv analyze
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from dotenv import load_dotenv
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .adapter import COLS, HELD_OUT, HELD_OUT_KIND, MEASURES, MODEL_ID, prepare
from .adapter2 import N_BOOT, N_TR, SEED, col_r, deciles_for, fit_ridge, fold_indices
from .common import RESULTS_DIR, ROOT

OUT_DIR = RESULTS_DIR / "adapter1cv"


def run(args: argparse.Namespace) -> None:
    import modal

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = prepare()
    fn = modal.Function.from_name("hcp-validation-adapter", "train_and_eval")
    calls = {}
    for f, (train, val, test) in enumerate(fold_indices(len(p["subjects"]))):
        sx = StandardScaler().fit(p["X"][train])
        pca = PCA(n_components=256, random_state=SEED).fit(sx.transform(p["X"][train]))
        Z = pca.transform(sx.transform(p["X"]))
        Z = Z / Z[train].std(axis=0, keepdims=True)
        payload = {
            "model_id": MODEL_ID, "seed": SEED + f,
            "hyper": {"n_tokens": 4, "hidden": 1024, "input_dropout": 0.2, "lr": 3e-4, "weight_decay": 0.05,
                      "batch": 32, "eval_batch": 64, "epochs": 3, "label_sigma": 1.0, "max_steps": None},
            "brain": Z.astype(np.float32).tolist(), "gender": p["d"]["Gender"].tolist(),
            "age": p["d"]["Age"].tolist(), "measures": [MEASURES[c] for c in COLS],
            "deciles": deciles_for(p["Y"], train).tolist(), "train_idx": train.tolist(),
            "val_idx": val.tolist(), "test_idx": test.tolist(), "train_measures": list(range(N_TR)),
            "text_profiles": None,
        }
        calls[f] = (fn.spawn(payload), test.tolist())
    for f, (call, test) in calls.items():
        res = call.get()
        res["test_idx"] = test
        (OUT_DIR / f"fold{f}.json").write_text(json.dumps(res))
        print(f"fold {f}: best validation r {res['best_val_r']:.3f}, {res['minutes']:.0f} min", flush=True)


def analyze(args: argparse.Namespace) -> None:
    p = prepare()
    splits = fold_indices(len(p["subjects"]))
    data = []
    for f in range(len(splits)):
        res = json.loads((OUT_DIR / f"fold{f}.json").read_text())
        train, _, test = splits[f]
        arms = {a: np.array(v, dtype=float) for a, v in res["arms"].items()}
        ridge = fit_ridge(p["X"][train], p["Y"][train])(p["X"][test])
        cog = [COLS.index(c) for c in ("PicVocab_Unadj", "ReadEng_Unadj", "ProcSpeed_Unadj", "CardSort_Unadj",
                                       "Flanker_Unadj", "IWRD_TOT", "VSPLOT_TC")]
        z = ridge[:, cog]
        arms["decoded_ability_average"] = np.repeat(((z - z.mean(0)) / z.std(0)).mean(1, keepdims=True),
                                                    len(COLS), axis=1)
        arms["ridge_with_labels"] = ridge
        data.append((p["Y"][test], arms))
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, len(Y), size=(N_BOOT, len(Y))) for Y, _ in data]

    def stat(arm, cols, r=None):
        return float(np.mean([col_r(a[arm][slice(None) if r is None else b[r]][:, cols],
                                    Y[slice(None) if r is None else b[r]][:, cols]).mean()
                              for (Y, a), b in zip(data, boots)]))

    groups = {f"unseen {k}": [COLS.index(c) for c in HELD_OUT if HELD_OUT_KIND[c] == k]
              for k in ("cognition", "decision", "self_report")}
    groups["unseen, all"] = list(range(N_TR, len(COLS)))
    for g, cols in groups.items():
        print(g)
        B = {a: np.array([stat(a, cols, r) for r in range(N_BOOT)])
             for a in ("adapter", "adapter_shuffled", "no_brain", "decoded_ability_average", "ridge_with_labels")}
        for a, b in B.items():
            print(f"  {a:26s} {stat(a, cols):6.3f} [{np.percentile(b, 2.5):5.2f}, {np.percentile(b, 97.5):5.2f}]")
        for x, y in (("adapter", "adapter_shuffled"), ("adapter", "decoded_ability_average")):
            d = B[x] - B[y]
            print(f"    {x} - {y}: {stat(x, cols) - stat(y, cols):+.3f} "
                  f"[{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run")
    sub.add_parser("analyze")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    {"run": run, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
