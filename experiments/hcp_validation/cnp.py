"""
Replication on the UCLA Consortium for Neuropsychiatric Phenomics (OpenNeuro ds000030).

Pre-specified in PROGRESS.md (2026-09-28 09:30) before any analysis:
do task contrast maps predict delay discounting (patience) beyond age, gender,
diagnosis group, in-scanner performance and IQ?

Usage
-----
    python -m experiments.hcp_validation.cnp fetch --workers 8
    python -m experiments.hcp_validation.cnp analyze
"""

from __future__ import annotations

import argparse
import gzip
from concurrent.futures import ThreadPoolExecutor, as_completed

import nibabel as nib
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from .baselines import _LOW_DIM_ALPHAS, _TASK_ALPHAS, oof_incremental, oof_ridge
from .common import RESULTS_DIR, ROOT

SEED = 0
N_BOOT = 2000
DATA = ROOT / "data" / "cnp"
CACHE = DATA / "maps"
BASE_URL = "https://s3.amazonaws.com/openneuro/ds000030/ds000030_R1.0.5/uncompressed/derivatives/task/"

# Positive (non-negated) contrasts, by cope number from each task's design.con.
CONTRASTS = {
    "bart": {1: "Accept", 5: "AcceptParametric", 7: "Control", 9: "Explode", 11: "ExplodeParametric",
             13: "Reject", 17: "RejectParametric", 19: "AcceptParam-ExplodeParam", 23: "Explode-Reject"},
    "stopsignal": {1: "Go", 5: "StopSuccess", 7: "StopUnsuccess", 11: "Go-StopSuccess",
                   15: "StopSuccess-StopUnsuccess"},
    "taskswitch": {1: "ALL", 37: "CONGRUENT-INCONGRUENT", 39: "SWITCH-NOSWITCH"},
}
FEATURES = [f"{t}:{n}" for t, cs in CONTRASTS.items() for n in cs.values()]


def atlas_on_grid(ref: nib.Nifti1Image) -> np.ndarray:
    from nilearn import datasets, image

    sch = datasets.fetch_atlas_schaefer_2018(n_rois=400, yeo_networks=7, resolution_mm=2,
                                             data_dir=str(ROOT / "atlas_cache"))
    resampled = image.resample_to_img(sch.maps, ref, interpolation="nearest", copy_header=True,
                                      force_resample=True)
    return np.asarray(resampled.get_fdata()).astype(int)


def fetch_subject(sub: str, labels: np.ndarray) -> np.ndarray | None:
    rows = []
    for task, copes in CONTRASTS.items():
        for n in copes:
            r = requests.get(f"{BASE_URL}{sub}/{task}.feat/stats/cope{n}.nii.gz", timeout=120)
            if r.status_code != 200:
                return None
            img = nib.Nifti1Image.from_bytes(gzip.decompress(r.content))
            data = np.asarray(img.get_fdata(), dtype=np.float32)
            rows.append(np.array([data[labels == p].mean() if (labels == p).any() else np.nan
                                  for p in range(1, 401)], dtype=np.float32))
    return np.stack(rows)


def fetch(args: argparse.Namespace) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    subs = pd.read_csv(DATA / "participants.tsv", sep="\t")["participant_id"].tolist()
    ref_bytes = requests.get(f"{BASE_URL}sub-10159/bart.feat/mask.nii.gz", timeout=60).content
    ref = nib.Nifti1Image.from_bytes(gzip.decompress(ref_bytes))
    labels = atlas_on_grid(ref)
    print(f"atlas parcels present on the 3x3x4 mm grid: {len(np.unique(labels)) - 1}")
    todo = [s for s in subs if not (CACHE / f"{s}.npy").exists() and not (CACHE / f"{s}.missing").exists()]

    def work(sub: str) -> None:
        try:
            m = fetch_subject(sub, labels)
        except Exception as exc:  # network failures are retried by rerunning
            print(f"{sub}: {type(exc).__name__}")
            return
        if m is None:
            (CACHE / f"{sub}.missing").touch()
        else:
            np.save(CACHE / f"{sub}.npy", m)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in tqdm(as_completed([pool.submit(work, s) for s in todo]), total=len(todo)):
            pass
    print(f"maps: {len(list(CACHE.glob('*.npy')))}, missing a task: {len(list(CACHE.glob('*.missing')))}")


def col_r(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(p, y)[0, 1])


def analyze(args: argparse.Namespace) -> None:
    ph = DATA / "phenotype"
    part = pd.read_csv(DATA / "participants.tsv", sep="\t").set_index("participant_id")
    disc = pd.read_csv(ph / "discounting.tsv", sep="\t").set_index("participant_id")
    wais = pd.read_csv(ph / "wais.tsv", sep="\t").set_index("participant_id")
    perf_cols = {
        "bart": ["bart_meanadjustedpumps", "bart_blueexplosions", "bart_medianrt"],
        "stopsignal": ["sst_ses_mean_rt", "sst_ses_percent_inhib", "sst_ses_ssd50"],
        "taskswitch": ["ts_accuracy", "ts_costshort", "ts_costlong", "ts_interference"],
    }
    perf = pd.concat([pd.read_csv(ph / f"{t}.tsv", sep="\t").set_index("participant_id")[c]
                      for t, c in perf_cols.items()], axis=1)
    iq_cols = [c for c in ("mr_totalraw", "voc_totalraw", "lns_totalraw") if c in wais.columns]

    subs = sorted(p.stem for p in CACHE.glob("*.npy"))
    d = pd.DataFrame(index=pd.Index(subs))
    d["patience"] = -disc["ddt_log_total_k"]
    d["age"] = part["age"].astype(float)
    d["female"] = (part["gender"] == "F").astype(float)
    for g in ("SCHZ", "BIPOLAR", "ADHD"):
        d[g] = (part["diagnosis"] == g).astype(float)
    d = d.join(perf).join(wais[iq_cols])
    d = d.apply(pd.to_numeric, errors="coerce").dropna()
    X = np.stack([np.load(CACHE / f"{s}.npy").ravel() for s in d.index])
    X = np.nan_to_num(X, nan=np.nanmean(X))
    y = d[["patience"]].to_numpy(float)
    base_cols = [c for c in d.columns if c != "patience"]
    base = d[base_cols].to_numpy(float)
    print(f"n with maps, discounting and all base variables: {len(d)}  "
          f"(diagnosis: {int(d['SCHZ'].sum())} SCHZ, {int(d['BIPOLAR'].sum())} BIPOLAR, "
          f"{int(d['ADHD'].sum())} ADHD, {len(d) - int(d[['SCHZ', 'BIPOLAR', 'ADHD']].sum().sum())} control)")
    print(f"base variables ({len(base_cols)}): {base_cols}")

    p_base = oof_ridge(base, y, _LOW_DIM_ALPHAS)[:, 0]
    p_both = oof_incremental(base, X, y, _TASK_ALPHAS)[:, 0]
    p_brain = oof_ridge(X, y, _TASK_ALPHAS)[:, 0]
    yy = y[:, 0]
    idx = np.random.default_rng(SEED).integers(0, len(yy), size=(N_BOOT, len(yy)))

    def ci(f) -> tuple[float, float]:
        return tuple(np.percentile([f(i) for i in idx], [2.5, 97.5]))

    rows = []
    for name, p in (("base", p_base), ("brain only", p_brain), ("base + brain", p_both)):
        lo, hi = ci(lambda i, p=p: col_r(p[i], yy[i]))
        print(f"  {name:14s} r = {col_r(p, yy):+.3f} [{lo:+.3f}, {hi:+.3f}]")
        rows.append({"model": name, "r": col_r(p, yy), "ci_lo": lo, "ci_hi": hi})
    gain = col_r(p_both, yy) - col_r(p_base, yy)
    lo, hi = ci(lambda i: col_r(p_both[i], yy[i]) - col_r(p_base[i], yy[i]))
    verdict = "REPLICATED" if lo > 0 else "NOT REPLICATED"
    print(f"\nPre-specified test: gain from brain beyond base = {gain:+.3f} [{lo:+.3f}, {hi:+.3f}]  -> {verdict}")
    rows.append({"model": "gain", "r": gain, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(rows).round(3).to_csv(RESULTS_DIR / "cnp_replication.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--workers", type=int, default=8)
    sub.add_parser("analyze")
    args = ap.parse_args()
    {"fetch": fetch, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
