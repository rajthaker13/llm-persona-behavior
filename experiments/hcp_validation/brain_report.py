"""
Exploratory: describe the scan itself in words, with no trained decoder.

Each person's task activation is summarized as the strength of each main task
contrast within each of the seven Yeo networks, expressed as a percentile
within the sample. A language model reads that report and predicts behavior
from what it knows about brain function.

No behavioral labels are used to build the description, so nothing is fitted
and relatives in the sample cannot leak information through a decoder.

Runs on the 762 development subjects only. The sealed subjects have been used
for confirmation and are not touched here.

Usage
-----
    python -m experiments.hcp_validation.brain_report run --model qwen2.5-32b
    python -m experiments.hcp_validation.brain_report analyze --model qwen2.5-32b
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib

import h5py
import nibabel as nib
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from .common import RESULTS_DIR, ROOT, TARGETS, TARGET_COLS, load_behaviour, percentile_rank
from .compute_task_maps import FEATURE_NAMES
from .confirm import TASK_H5, report
from .llm_arms import SYSTEM, predict_all

SEED = 0
NETWORKS = {
    "Vis": "Visual", "SomMot": "Somatomotor", "DorsAttn": "Dorsal attention",
    "SalVentAttn": "Salience / ventral attention", "Limbic": "Limbic (orbitofrontal, temporal pole)",
    "Cont": "Frontoparietal control", "Default": "Default mode",
}
CONTRASTS = {
    "WM:2BK-0BK": "Working memory task: 2-back minus 0-back (response to memory load)",
    "GAMBLING:REWARD": "Gambling task: reward blocks versus baseline",
    "GAMBLING:REWARD-PUNISH": "Gambling task: reward minus loss blocks",
    "LANGUAGE:STORY-MATH": "Language task: listening to stories minus mental arithmetic",
    "SOCIAL:TOM-RANDOM": "Social task: shapes interacting socially minus moving randomly",
    "RELATIONAL:REL-MATCH": "Relational task: relational reasoning minus simple matching",
    "EMOTION:FACES-SHAPES": "Emotion task: fearful and angry faces minus shapes",
    "MOTOR:CUE": "Motor task: response to the visual cue",
}


def parcel_networks() -> list[str]:
    """Yeo network short name for each of the 400 Schaefer parcels, LH then RH."""
    out = []
    for hemi in ("lh", "rh"):
        path = ROOT / "atlas_cache" / f"{hemi}.Schaefer2018_400Parcels_7Networks_order.annot"
        _, _, names = nib.freesurfer.read_annot(str(path))
        out += [n.decode().split("_")[2] for n in names[1:]]
    assert len(out) == 400
    return out


def build_reports(subjects: list[str]) -> pd.DataFrame:
    """Percentile (within these subjects) of mean activation per contrast and network."""
    with h5py.File(TASK_H5, "r") as f:
        ids = [x.decode() for x in f["subject_ids"][:]]
        feats = f["features"][:].reshape(len(ids), len(FEATURE_NAMES), 400)
    pos = {s: i for i, s in enumerate(ids)}
    nets = np.array(parcel_networks())
    X = feats[[pos[s] for s in subjects]]
    cols = {}
    for c in CONTRASTS:
        ci = FEATURE_NAMES.index(c)
        for n in NETWORKS:
            cols[(c, n)] = X[:, ci, nets == n].mean(axis=1)
    return percentile_rank(pd.DataFrame(cols, index=subjects))


def build_prompt(gender: str, age: str, rep: pd.Series) -> str:
    lines = ["Participant", f"- Gender: {'female' if gender == 'F' else 'male'}", f"- Age band: {age}",
             "- Brain activation measured with fMRI while the participant performed tasks in the scanner.",
             "  Each number is the participant's percentile rank within the study sample for the strength",
             "  of that activation contrast, averaged over a brain network (50 = typical for the sample)."]
    for c, desc in CONTRASTS.items():
        lines.append(f"    {desc}")
        lines.append("      " + "; ".join(f"{NETWORKS[n]}: {int(rep[(c, n)])}" for n in NETWORKS))
    lines += ["", "Measures to estimate (higher percentile = more of what is described)"]
    lines += [f"- {key}: {desc}" for key, (_, desc) in TARGETS.items()]
    return "\n".join(lines)


def dev_subjects(df: pd.DataFrame) -> list[str]:
    dev = pd.read_csv(RESULTS_DIR / "task_decoded_n762.csv", dtype={"subject": str})["subject"]
    return [s for s in dev if s in df.index]


def run(args: argparse.Namespace) -> None:
    df = load_behaviour()
    subjects = dev_subjects(df)
    rep = build_reports(subjects)
    shuf = rep.iloc[np.random.default_rng(SEED).permutation(len(rep))].set_axis(rep.index)
    rows = []
    for arm, table in (("report", rep), ("report_shuffled", shuf)):
        print(f"Arm '{arm}' on {args.model}: {len(subjects)} subjects", flush=True)
        prompts, key_of = {}, {}
        for s in subjects:
            p = build_prompt(df.at[s, "Gender"], df.at[s, "Age"], table.loc[s])
            k = hashlib.sha256(f"{args.model}\n{SYSTEM}\n{p}".encode()).hexdigest()
            prompts[k], key_of[s] = p, k
        preds = asyncio.run(predict_all(prompts, args.model, args.concurrency))
        rows += [{"subject": s, "target": t, "pred": v, "arm": f"llm_{arm}"}
                 for s in subjects if key_of[s] in preds for t, v in preds[key_of[s]].items()]
    path = RESULTS_DIR / f"pred_report_{args.model}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Wrote {path}")


def analyze(args: argparse.Namespace) -> None:
    df = load_behaviour()
    frames = [pd.read_csv(RESULTS_DIR / f"pred_report_{args.model}.csv", dtype={"subject": str})]
    base = RESULTS_DIR / f"pred_llm_{args.model}.csv"
    if base.exists():
        frames.append(pd.read_csv(base, dtype={"subject": str}))
    long = pd.concat(frames)
    wanted = ["llm_neo", "llm_task_profile", "llm_report", "llm_report_shuffled"]
    wide = {a: g.pivot(index="subject", columns="target", values="pred")[TARGET_COLS].dropna()
            for a, g in long.groupby("arm") if a in wanted}
    keep = sorted(set.intersection(*(set(w.index) for w in wide.values())) & set(dev_subjects(df)))
    P = {a: wide[a].loc[keep].to_numpy(float) for a in wanted if a in wide}
    Y = df.loc[keep, TARGET_COLS].to_numpy(float)
    contrasts = [("llm_report", "llm_report_shuffled")] + [("llm_report", b) for b in ("llm_neo", "llm_task_profile") if b in P]
    rows = report(P, Y, contrasts, f"Activation report, {args.model} (development subjects)")
    pd.DataFrame(rows).round(3).to_csv(RESULTS_DIR / f"report_summary_{args.model}.csv", index=False)
    from .extensions import col_r
    per = pd.DataFrame({a: col_r(p, Y) for a, p in P.items()}, index=TARGET_COLS).round(2)
    print("\n" + per[[TARGETS[t][0] == "behaviour" for t in TARGET_COLS]].to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--model", default="qwen2.5-32b")
        p.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    {"run": run, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
