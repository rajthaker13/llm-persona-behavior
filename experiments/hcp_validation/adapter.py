"""
Exploratory: brain adapter for a frozen open-weights language model.

Trains on some people and some measures, then tests on different people, both
on the measures it trained on and on measures it has never seen. The unseen
measures are the point: a trained regression cannot predict a measure it has
no labels for, but a language model can be asked about it in words.

Uses the 762 development subjects only. Subjects are split once into
train / validation / test. No measure derived from a held-out measure is used
in training (no composites, no sub-scores, no in-scanner performance).

Usage
-----
    modal deploy experiments/hcp_validation/adapter_modal.py
    python -m experiments.hcp_validation.adapter run [--smoke]
    python -m experiments.hcp_validation.adapter analyze
"""

from __future__ import annotations

import argparse
import json

import h5py
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from .baselines import _TASK_ALPHAS
from .common import CSV_PATH, RESULTS_DIR, ROOT, TARGETS
from .confirm import TASK_H5

SEED = 0
N_BOOT = 2000
MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
N_VAL, N_TEST = 80, 162

# Never seen during adapter training, in any form.
HELD_OUT: dict[str, str] = {
    "DDisc_AUC_40K": TARGETS["DDisc_AUC_40K"][1],
    "DDisc_AUC_200": TARGETS["DDisc_AUC_200"][1],
    "PMAT24_A_CR": TARGETS["PMAT24_A_CR"][1],
    "ListSort_Unadj": TARGETS["ListSort_Unadj"][1],
    "PicSeq_Unadj": TARGETS["PicSeq_Unadj"][1],
    "ER40_CR": TARGETS["ER40_CR"][1],
    "Loneliness_Unadj": TARGETS["Loneliness_Unadj"][1],
    "LifeSatisf_Unadj": TARGETS["LifeSatisf_Unadj"][1],
}
HELD_OUT_KIND = {"DDisc_AUC_40K": "decision", "DDisc_AUC_200": "decision", "PMAT24_A_CR": "cognition",
                 "ListSort_Unadj": "cognition", "PicSeq_Unadj": "cognition", "ER40_CR": "cognition",
                 "Loneliness_Unadj": "self_report", "LifeSatisf_Unadj": "self_report"}

# Measure text is kept exactly as run (British spelling); it is part of the adapter prompts.
TRAINED: dict[str, str] = {
    **{k: TARGETS[k][1] for k in (
        "CardSort_Unadj", "Flanker_Unadj", "IWRD_TOT", "VSPLOT_TC", "SCPT_SEN", "PSQI_Score",
        "Friendship_Unadj", "PercHostil_Unadj", "PercReject_Unadj", "EmotSupp_Unadj", "InstruSupp_Unadj",
        "PercStress_Unadj", "MeanPurp_Unadj", "PosAffect_Unadj", "Sadness_Unadj", "FearAffect_Unadj",
        "AngAffect_Unadj", "AngAggr_Unadj", "SelfEff_Unadj")},
    "PicVocab_Unadj": "Vocabulary: matching spoken words to pictures",
    "ReadEng_Unadj": "Reading: pronouncing written words of increasing difficulty",
    "ProcSpeed_Unadj": "Processing speed: how many simple picture comparisons they complete in a fixed time",
    "SCPT_SPEC": "Sustained attention: proportion of non-targets correctly ignored in a long, repetitive task",
    "MMSE_Score": "Mini-Mental State Examination score, a brief screen of orientation, memory and attention",
    "Endurance_Unadj": "Physical endurance: distance covered in a two-minute walk",
    "GaitSpeed_Comp": "Usual walking speed over a short course",
    "Dexterity_Unadj": "Manual dexterity: speed at placing and removing pegs on a pegboard",
    "Strength_Unadj": "Grip strength",
    "Odor_Unadj": "Odor identification accuracy",
    "Taste_Unadj": "Perceived intensity of bitter taste",
    "Noise_Comp": "Hearing: how much background noise they can tolerate while still recognising words "
                  "(higher = worse hearing in noise)",
    "Mars_Final": "Visual contrast sensitivity",
    "PainInterf_Tscore": "Self-reported interference of pain with daily activities",
    "AngHostil_Unadj": "Self-reported hostility and cynicism towards others",
    "FearSomat_Unadj": "Self-reported bodily symptoms of anxiety in the past week",
    "NEOFAC_O": "Self-reported personality: openness to experience",
    "NEOFAC_C": "Self-reported personality: conscientiousness",
    "NEOFAC_E": "Self-reported personality: extraversion",
    "NEOFAC_A": "Self-reported personality: agreeableness",
    "NEOFAC_N": "Self-reported personality: neuroticism",
}
MEASURES = {**TRAINED, **HELD_OUT}
COLS = list(MEASURES)
OUT = RESULTS_DIR / "adapter_result.json"


def prepare() -> dict:
    df = pd.read_csv(CSV_PATH, low_memory=False, usecols=["Subject", "Gender", "Age"] + COLS)
    df["Subject"] = df["Subject"].astype(str)
    df = df.set_index("Subject")
    dev = pd.read_csv(RESULTS_DIR / "task_decoded_n762.csv", dtype={"subject": str})["subject"].tolist()
    with h5py.File(TASK_H5, "r") as f:
        ids = [x.decode() for x in f["subject_ids"][:]]
        feats = f["features"][:]
    pos = {s: i for i, s in enumerate(ids)}
    subjects = [s for s in dev if s in df.index and s in pos]
    X = feats[[pos[s] for s in subjects]]
    d = df.loc[subjects]

    order = np.random.default_rng(SEED).permutation(len(subjects))
    test, val, train = order[:N_TEST], order[N_TEST:N_TEST + N_VAL], order[N_TEST + N_VAL:]

    # Deciles are ranked within training subjects' distribution for every measure.
    Y = d[COLS].to_numpy(float)
    dec = np.full(Y.shape, -1, dtype=int)
    for j in range(Y.shape[1]):
        ref = np.sort(Y[train, j][~np.isnan(Y[train, j])])
        ok = ~np.isnan(Y[:, j])
        pct = np.searchsorted(ref, Y[ok, j], side="right") / len(ref)
        dec[ok, j] = np.clip((pct * 10).astype(int), 0, 9)

    sx = StandardScaler().fit(X[train])
    pca = PCA(n_components=256, random_state=SEED).fit(sx.transform(X[train]))
    Z = pca.transform(sx.transform(X))
    Z = Z / Z[train].std(axis=0, keepdims=True)

    return {"subjects": subjects, "X": X, "Z": Z, "Y": Y, "dec": dec, "d": d,
            "train": train, "val": val, "test": test}


def decoded_profiles(p: dict) -> tuple[dict, np.ndarray, list[int]]:
    """
    Text baseline: decode the trained measures from the scan with ridge (fitted on
    training subjects), keep those that decode on validation subjects, and write
    them out as a profile for each test subject.
    """
    tr, va, te = p["train"], p["val"], p["test"]
    n_tr = len(TRAINED)
    Ytr = p["Y"][:, :n_tr]
    fill = np.nanmean(Ytr[tr], axis=0)
    Yfit = np.where(np.isnan(Ytr[tr]), fill, Ytr[tr])
    sx = StandardScaler().fit(p["X"][tr])
    model = RidgeCV(alphas=_TASK_ALPHAS, alpha_per_target=True).fit(sx.transform(p["X"][tr]), Yfit)
    pv, pt = model.predict(sx.transform(p["X"][va])), model.predict(sx.transform(p["X"][te]))
    keep = []
    for j in range(n_tr):
        ok = ~np.isnan(Ytr[va, j])
        if np.corrcoef(pv[ok, j], Ytr[va][ok, j])[0, 1] > 0.15:
            keep.append(j)
    pct = pd.DataFrame(pt).rank(pct=True).mul(100).round(0).to_numpy()
    profiles = {}
    for i, s in enumerate(te):
        lines = ["Estimated profile, as percentile rank within the study sample:"]
        lines += [f"  {TRAINED[COLS[j]]}: {int(pct[i, j])}" for j in keep]
        profiles[str(int(s))] = "\n".join(lines)
    return profiles, pt, keep


def run(args: argparse.Namespace) -> None:
    import modal

    p = prepare()
    profiles, _, keep = decoded_profiles(p)
    print(f"subjects: train {len(p['train'])}, val {len(p['val'])}, test {len(p['test'])}; "
          f"measures: {len(TRAINED)} trained, {len(HELD_OUT)} held out; "
          f"text profile uses {len(keep)} decoded measures: {[COLS[j] for j in keep]}")
    hyper = {"n_tokens": 4, "hidden": 1024, "input_dropout": 0.2, "lr": 3e-4, "weight_decay": 0.05,
             "batch": 32, "eval_batch": 64, "epochs": 3, "label_sigma": 1.0, "max_steps": None}
    train, val, test = p["train"].tolist(), p["val"].tolist(), p["test"].tolist()
    if args.smoke:
        hyper |= {"epochs": 1, "max_steps": 20}
        train, val, test = train[:64], val[:16], test[:16]
        profiles = {k: v for k, v in profiles.items() if int(k) in set(test)}
    payload = {
        "model_id": MODEL_ID, "seed": SEED, "hyper": hyper,
        "brain": p["Z"].astype(np.float32).tolist(),
        "gender": p["d"]["Gender"].tolist(), "age": p["d"]["Age"].tolist(),
        "measures": [MEASURES[c] for c in COLS], "deciles": p["dec"].tolist(),
        "train_idx": train, "val_idx": val, "test_idx": test,
        "train_measures": list(range(len(TRAINED))), "text_profiles": profiles,
    }
    fn = modal.Function.from_name("hcp-validation-adapter", "train_and_eval")
    result = fn.remote(payload)
    result["test_idx"] = test
    path = RESULTS_DIR / ("adapter_smoke.json" if args.smoke else "adapter_result.json")
    path.write_text(json.dumps(result))
    print(json.dumps(result["log"], indent=1))
    print(f"best validation r {result['best_val_r']:.3f}, {result['minutes']:.1f} minutes. Wrote {path}")


def col_r(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    out = np.zeros(P.shape[1])
    for j in range(P.shape[1]):
        ok = ~np.isnan(Y[:, j]) & ~np.isnan(P[:, j])
        if ok.sum() > 10 and P[ok, j].std() > 0:
            out[j] = np.corrcoef(P[ok, j], Y[ok, j])[0, 1]
    return out


def analyze(args: argparse.Namespace) -> None:
    p = prepare()
    result = json.loads(OUT.read_text())
    test = np.array(result["test_idx"])
    Y = p["Y"][test]
    arms = {a: np.array(v, dtype=float) for a, v in result["arms"].items()}

    # Trained-model references, fitted on training subjects.
    tr = p["train"]
    fill = np.nanmean(p["Y"][tr], axis=0)
    sx = StandardScaler().fit(p["X"][tr])
    ridge = RidgeCV(alphas=_TASK_ALPHAS, alpha_per_target=True).fit(
        sx.transform(p["X"][tr]), np.where(np.isnan(p["Y"][tr]), fill, p["Y"][tr]))
    arms["ridge_with_labels"] = ridge.predict(sx.transform(p["X"][test]))
    # What a regression can say about an unseen measure: the average of what it decodes for
    # the cognitive measures it was trained on.
    cog = [COLS.index(c) for c in ("PicVocab_Unadj", "ReadEng_Unadj", "ProcSpeed_Unadj", "CardSort_Unadj",
                                   "Flanker_Unadj", "IWRD_TOT", "VSPLOT_TC")]
    z = (arms["ridge_with_labels"][:, cog] - arms["ridge_with_labels"][:, cog].mean(0)) / \
        arms["ridge_with_labels"][:, cog].std(0)
    arms["decoded_ability_average"] = np.repeat(z.mean(1, keepdims=True), len(COLS), axis=1)

    n_tr = len(TRAINED)
    groups = {"trained measures": list(range(n_tr))}
    for kind in ("cognition", "decision", "self_report"):
        groups[f"unseen {kind}"] = [COLS.index(c) for c in HELD_OUT if HELD_OUT_KIND[c] == kind]
    groups["unseen, all"] = list(range(n_tr, len(COLS)))

    idx = np.random.default_rng(SEED).integers(0, len(test), size=(N_BOOT, len(test)))
    print(f"\n{MODEL_ID}   test subjects: {len(test)}   best validation r: {result['best_val_r']:.3f}\n")
    order = ["no_brain", "adapter_shuffled", "text_profile", "adapter", "decoded_ability_average",
             "ridge_with_labels"]
    rows = []
    for g, cols in groups.items():
        print(g)
        for a in order:
            if a not in arms:
                continue
            m = col_r(arms[a][:, cols], Y[:, cols]).mean()
            b = [col_r(arms[a][i][:, cols], Y[i][:, cols]).mean() for i in idx[:500]]
            lo, hi = np.percentile(b, [2.5, 97.5])
            print(f"  {a:26s} {m:6.3f} [{lo:5.2f}, {hi:5.2f}]")
            rows.append({"group": g, "arm": a, "mean_r": m, "ci_lo": lo, "ci_hi": hi})
        for a, b_ in (("adapter", "adapter_shuffled"), ("adapter", "text_profile"),
                      ("adapter", "decoded_ability_average")):
            d = [(col_r(arms[a][i][:, cols], Y[i][:, cols]) - col_r(arms[b_][i][:, cols], Y[i][:, cols])).mean()
                 for i in idx[:500]]
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"    {a} - {b_}: {np.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print()
    per = pd.DataFrame({a: col_r(arms[a], Y) for a in order if a in arms}, index=COLS).round(2)
    print(per.iloc[n_tr:].to_string())
    pd.DataFrame(rows).round(3).to_csv(RESULTS_DIR / "adapter_summary.csv", index=False)
    per.to_csv(RESULTS_DIR / "adapter_per_measure.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline end to end")
    sub.add_parser("analyze")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    {"run": run, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
