"""
Exploratory: residual brain adapter, cross-fitted over the development subjects.

The language model reads a text profile decoded from the scan and, in addition,
soft tokens from a trained adapter. Five folds: each person is tested exactly
once by a model that never saw them. Everything fitted (scaling, PCA, the ridge
decoder behind the text profile, the adapter) uses that fold's training people.

Held-out measures are never used in training in any form.

Usage
-----
    modal deploy experiments/hcp_validation/adapter2_modal.py
    python -m experiments.hcp_validation.adapter2 run [--smoke] [--folds 0 1 2 3 4]
    python -m experiments.hcp_validation.adapter2 analyze
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from .adapter import COLS, HELD_OUT, HELD_OUT_KIND, MEASURES, MODEL_ID, TRAINED, prepare
from .baselines import _TASK_ALPHAS
from .common import RESULTS_DIR, ROOT

SEED = 0
N_FOLDS = 5
N_VAL = 80
N_BOOT = 1000
MIN_DECODE_R = 0.15
OUT_DIR = RESULTS_DIR / "adapter2"

SHORT = {
    "CardSort_Unadj": "cognitive flexibility", "Flanker_Unadj": "inhibitory control",
    "IWRD_TOT": "verbal memory", "VSPLOT_TC": "spatial orientation", "SCPT_SEN": "sustained attention (hits)",
    "PSQI_Score": "poor sleep quality", "Friendship_Unadj": "friendship", "PercHostil_Unadj": "perceived hostility",
    "PercReject_Unadj": "perceived rejection", "EmotSupp_Unadj": "emotional support",
    "InstruSupp_Unadj": "practical support", "PercStress_Unadj": "perceived stress",
    "MeanPurp_Unadj": "meaning and purpose", "PosAffect_Unadj": "positive affect", "Sadness_Unadj": "sadness",
    "FearAffect_Unadj": "anxiety", "AngAffect_Unadj": "anger", "AngAggr_Unadj": "physical aggression",
    "SelfEff_Unadj": "self-efficacy", "PicVocab_Unadj": "vocabulary", "ReadEng_Unadj": "reading",
    "ProcSpeed_Unadj": "processing speed", "SCPT_SPEC": "sustained attention (correct rejections)",
    "MMSE_Score": "mental state exam", "Endurance_Unadj": "walking endurance", "GaitSpeed_Comp": "walking speed",
    "Dexterity_Unadj": "manual dexterity", "Strength_Unadj": "grip strength", "Odor_Unadj": "odor identification",
    "Taste_Unadj": "bitter taste intensity", "Noise_Comp": "difficulty hearing in noise",
    "Mars_Final": "visual contrast sensitivity", "PainInterf_Tscore": "pain interference",
    "AngHostil_Unadj": "hostility", "FearSomat_Unadj": "bodily anxiety symptoms", "NEOFAC_O": "openness",
    "NEOFAC_C": "conscientiousness", "NEOFAC_E": "extraversion", "NEOFAC_A": "agreeableness",
    "NEOFAC_N": "neuroticism",
}
assert set(SHORT) == set(TRAINED)
N_TR = len(TRAINED)


def fold_indices(n: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    out = []
    for rest, test in KFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.arange(n)):
        rest = np.random.default_rng(SEED).permutation(rest)
        out.append((rest[N_VAL:], rest[:N_VAL], test))
    return out


def fit_ridge(X: np.ndarray, Y: np.ndarray):
    fill = np.nanmean(Y, axis=0)
    sx = StandardScaler().fit(X)
    model = RidgeCV(alphas=_TASK_ALPHAS, alpha_per_target=True).fit(sx.transform(X), np.where(np.isnan(Y), fill, Y))
    return lambda Z: model.predict(sx.transform(Z))


def decode_profile(p: dict, train: np.ndarray) -> tuple[np.ndarray, list[int], np.ndarray]:
    """
    Decoded trained measures for every subject, as percentiles against the training
    people's out-of-fold decoded values. Training people get out-of-fold values, so
    their profiles are as noisy as a test person's.
    """
    X, Y = p["X"], p["Y"][:, :N_TR]
    oof = np.zeros((len(train), N_TR))
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(train):
        oof[b] = fit_ridge(X[train[a]], Y[train[a]])(X[train[b]])
    decoded = fit_ridge(X[train], Y[train])(X)
    decoded[train] = oof
    reliab = np.array([np.corrcoef(oof[~np.isnan(Y[train, j]), j], Y[train][~np.isnan(Y[train, j]), j])[0, 1]
                       for j in range(N_TR)])
    keep = [j for j in range(N_TR) if reliab[j] > MIN_DECODE_R]
    pct = np.zeros((len(X), len(keep)), dtype=int)
    for i, j in enumerate(keep):
        ref = np.sort(oof[:, j])
        pct[:, i] = np.clip(np.searchsorted(ref, decoded[:, j]) / len(ref) * 100, 0, 100).astype(int)
    return pct, keep, decoded


def deciles_for(Y: np.ndarray, train: np.ndarray) -> np.ndarray:
    dec = np.full(Y.shape, -1, dtype=int)
    for j in range(Y.shape[1]):
        ref = np.sort(Y[train, j][~np.isnan(Y[train, j])])
        ok = ~np.isnan(Y[:, j])
        dec[ok, j] = np.clip((np.searchsorted(ref, Y[ok, j], side="right") / len(ref) * 10).astype(int), 0, 9)
    return dec


def build_payload(p: dict, fold: int, smoke: bool) -> dict:
    train, val, test = fold_indices(len(p["subjects"]))[fold]
    sx = StandardScaler().fit(p["X"][train])
    pca = PCA(n_components=256, random_state=SEED).fit(sx.transform(p["X"][train]))
    Z = pca.transform(sx.transform(p["X"]))
    Z = Z / Z[train].std(axis=0, keepdims=True)
    pct, keep, _ = decode_profile(p, train)
    hyper = {"n_tokens": 4, "hidden": 1024, "input_dropout": 0.2, "lr": 3e-4, "weight_decay": 0.05,
             "batch": 32, "eval_batch": 96, "epochs": 2, "checks_per_epoch": 2, "label_sigma": 1.0,
             "max_steps": None}
    train, val, test = train.tolist(), val.tolist(), test.tolist()
    if smoke:
        hyper |= {"max_steps": 20, "checks_per_epoch": 1}
        train, val, test = train[:64], val[:16], test[:16]
    return {
        "model_id": MODEL_ID, "seed": SEED + fold, "fold": fold, "hyper": hyper,
        "brain": Z.astype(np.float32).tolist(),
        "gender": p["d"]["Gender"].tolist(), "age": p["d"]["Age"].tolist(),
        "measures": [MEASURES[c] for c in COLS], "deciles": deciles_for(p["Y"], np.array(train)).tolist(),
        "profile": pct.tolist(), "profile_names": [SHORT[COLS[j]] for j in keep], "profile_measure": keep,
        "train_idx": train, "val_idx": val, "test_idx": test, "train_measures": list(range(N_TR)),
    }


def run(args: argparse.Namespace) -> None:
    import modal

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = prepare()
    fn = modal.Function.from_name("hcp-validation-adapter2", "train_and_eval")
    folds = [0] if args.smoke else args.folds
    calls = {}
    for f in folds:
        payload = build_payload(p, f, args.smoke)
        print(f"fold {f}: train {len(payload['train_idx'])}, val {len(payload['val_idx'])}, "
              f"test {len(payload['test_idx'])}; text profile has {len(payload['profile_names'])} items: "
              f"{payload['profile_names']}", flush=True)
        calls[f] = (fn.spawn(payload), payload["test_idx"])
    for f, (call, test) in calls.items():
        result = call.get()
        result["test_idx"] = test
        name = "smoke.json" if args.smoke else f"fold{f}.json"
        (OUT_DIR / name).write_text(json.dumps(result))
        print(f"fold {f}: text-only validation r {result['val_r_text_only']:.3f}, best with adapter "
              f"{result['best_val_r']:.3f}, adapter kept: {result['adapter_kept']}, "
              f"{result['minutes']:.0f} min\n  log: {result['log']}", flush=True)


def col_r(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    out = np.zeros(P.shape[1])
    for j in range(P.shape[1]):
        ok = ~np.isnan(Y[:, j]) & ~np.isnan(P[:, j])
        if ok.sum() > 10 and P[ok, j].std() > 0:
            out[j] = np.corrcoef(P[ok, j], Y[ok, j])[0, 1]
    return out


def analyze(args: argparse.Namespace) -> None:
    p = prepare()
    folds = sorted(int(f.stem[4:]) for f in OUT_DIR.glob("fold*.json"))
    splits = fold_indices(len(p["subjects"]))
    data = []  # per fold: (Y_test, {arm: predictions})
    for f in folds:
        res = json.loads((OUT_DIR / f"fold{f}.json").read_text())
        train, _, test = splits[f]
        assert list(test) == res["test_idx"]
        arms = {a: np.array(v, dtype=float) for a, v in res["arms"].items()}
        arms["ridge_with_labels"] = fit_ridge(p["X"][train], p["Y"][train])(p["X"][test])
        cog = [COLS.index(c) for c in ("PicVocab_Unadj", "ReadEng_Unadj", "ProcSpeed_Unadj", "CardSort_Unadj",
                                       "Flanker_Unadj", "IWRD_TOT", "VSPLOT_TC")]
        z = arms["ridge_with_labels"][:, cog]
        z = ((z - z.mean(0)) / z.std(0)).mean(1, keepdims=True)
        arms["decoded_ability_average"] = np.repeat(z, len(COLS), axis=1)
        data.append((p["Y"][test], arms))
        print(f"fold {f}: n={len(test)}, validation r text only {res['val_r_text_only']:.3f} -> "
              f"with adapter {res['best_val_r']:.3f} (kept: {res['adapter_kept']})")

    groups = {"trained measures": list(range(N_TR))}
    for kind in ("cognition", "decision", "self_report"):
        groups[f"unseen {kind}"] = [COLS.index(c) for c in HELD_OUT if HELD_OUT_KIND[c] == kind]
    groups["unseen, all"] = list(range(N_TR, len(COLS)))
    order = ["no_brain", "text_other", "text", "text_tokens_other", "text_tokens",
             "decoded_ability_average", "ridge_with_labels"]
    contrasts = [("text_tokens", "text"), ("text_tokens", "text_tokens_other"), ("text", "text_other"),
                 ("text_tokens", "decoded_ability_average"), ("ridge_with_labels", "text_tokens")]
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, len(Y), size=(N_BOOT, len(Y))) for Y, _ in data]

    def stat(arm: str, cols: list[int], resample: int | None = None) -> float:
        rs = []
        for (Y, arms), idx in zip(data, boots):
            i = slice(None) if resample is None else idx[resample]
            rs.append(col_r(arms[arm][i][:, cols], Y[i][:, cols]).mean())
        return float(np.mean(rs))

    n = sum(len(Y) for Y, _ in data)
    print(f"\n{MODEL_ID}   folds: {len(data)}   people tested: {n}\n")
    rows = []
    for g, cols in groups.items():
        print(g)
        b = {a: np.array([stat(a, cols, r) for r in range(N_BOOT)]) for a in order}
        for a in order:
            lo, hi = np.percentile(b[a], [2.5, 97.5])
            print(f"  {a:26s} {stat(a, cols):6.3f} [{lo:5.2f}, {hi:5.2f}]")
            rows.append({"group": g, "arm": a, "mean_r": stat(a, cols), "ci_lo": lo, "ci_hi": hi})
        for x, y in contrasts:
            d = b[x] - b[y]
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"    {x} - {y}: {stat(x, cols) - stat(y, cols):+.3f} [{lo:+.3f}, {hi:+.3f}]")
            rows.append({"group": g, "arm": f"{x} - {y}", "mean_r": stat(x, cols) - stat(y, cols),
                         "ci_lo": lo, "ci_hi": hi})
        print()
    per = pd.DataFrame({a: [stat(a, [j]) for j in range(len(COLS))] for a in order}, index=COLS).round(2)
    print(per.iloc[N_TR:].to_string())
    pd.DataFrame(rows).round(3).to_csv(RESULTS_DIR / "adapter2_summary.csv", index=False)
    per.to_csv(RESULTS_DIR / "adapter2_per_measure.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    sub.add_parser("analyze")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    {"run": run, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
