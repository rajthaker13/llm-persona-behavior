"""
Resumable, parallel FC computation for the full HCP sample.

Differs from scripts/compute_hcp_fc.py in that each subject's matrix is saved
as soon as it is computed, so an interrupted run loses nothing, and subjects
are processed in parallel. Each resting run is ~439 MB; a subject is ~1.75 GB.

Usage
-----
    python -m experiments.hcp_validation.compute_fc --n-subjects 300 --workers 4
    python -m experiments.hcp_validation.compute_fc --pack-only

Stop it any time with Ctrl-C and rerun the same command to continue.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from .common import CSV_PATH, NEO_COLS, ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import compute_hcp_fc as hcp  # noqa: E402

CACHE_DIR = ROOT / "data" / "hcp" / "fc_cache"
OUT_H5 = ROOT / "data" / "hcp" / "HCP_FC_Schaefer400_7Net.h5"
SEED_H5 = ROOT / "data" / "hcp" / "HCP_FC_test.h5"


def seed_cache() -> None:
    """Reuse matrices already computed by the original script."""
    if not SEED_H5.exists():
        return
    with h5py.File(SEED_H5, "r") as f:
        for sid, fc in zip(f["subject_ids"][:], f["fc_matrices"][:]):
            path = CACHE_DIR / f"{sid.decode()}.npy"
            if not path.exists():
                np.save(path, fc.astype(np.float32))


def pack() -> None:
    files = sorted(CACHE_DIR.glob("*.npy"))
    with h5py.File(OUT_H5, "w") as f:
        f.create_dataset("fc_matrices", data=np.stack([np.load(p) for p in files]).astype(np.float32),
                         compression="gzip", compression_opts=4)
        f.create_dataset("subject_ids", data=np.array([p.stem for p in files], dtype="S10"))
    print(f"Packed {len(files)} subjects -> {OUT_H5}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-subjects", type=int, default=None, help="total subjects wanted in the cache")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pack-only", action="store_true")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    seed_cache()
    if args.pack_only:
        return pack()

    df = pd.read_csv(CSV_PATH, low_memory=False, usecols=["Subject", "3T_RS-fMRI_Count"] + NEO_COLS)
    df = df[(df["3T_RS-fMRI_Count"] == 4)].dropna(subset=NEO_COLS)
    subjects = df["Subject"].astype(str).tolist()
    done = {p.stem for p in CACHE_DIR.glob("*.npy")}
    todo = [s for s in subjects if s not in done]
    if args.n_subjects:
        todo = todo[:max(0, args.n_subjects - len(done))]
    print(f"{len(done)} cached, {len(todo)} to compute (~{len(todo) * 1.75:.0f} GB to download)")

    labels = hcp._build_schaefer_cifti_mask(400)
    key, secret = os.environ["HCP_ACCESS_KEY"], os.environ["HCP_SECRET_KEY"]

    def work(subject: str) -> str | None:
        with tempfile.TemporaryDirectory() as tmp:
            fc = hcp.compute_subject_fc(hcp._s3_client(key, secret), subject, labels, 400, Path(tmp))
        if fc is None:
            return None
        np.save(CACHE_DIR / f"{subject}.npy", fc.astype(np.float32))
        return subject

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, s) for s in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Subjects"):
            fut.result()
    pack()


if __name__ == "__main__":
    main()
