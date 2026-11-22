"""
Task-activation features for the full HCP sample. Resumable and parallel.

Downloads each subject's precomputed level-2 contrast maps for the seven HCP
tasks (~36 MB per subject, against ~1.75 GB for resting-state time series),
averages them within Schaefer-400 parcels and saves a (28, 400) array.

Usage
-----
    python -m experiments.hcp_validation.compute_task_maps --workers 6
    python -m experiments.hcp_validation.compute_task_maps --pack-only
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
from botocore.exceptions import ClientError
from dotenv import load_dotenv
from tqdm import tqdm

from .common import ROOT, load_behaviour

sys.path.insert(0, str(ROOT / "scripts"))
import compute_hcp_fc as hcp  # noqa: E402

CACHE_DIR = ROOT / "data" / "hcp" / "task_cache"
OUT_H5 = ROOT / "data" / "hcp" / "HCP_task_maps_Schaefer400.h5"

CONTRASTS: dict[str, list[str]] = {
    "WM": ["2BK", "0BK", "2BK-0BK", "BODY", "FACE", "PLACE", "TOOL"],
    "GAMBLING": ["PUNISH", "REWARD", "REWARD-PUNISH"],
    "MOTOR": ["CUE", "LF", "LH", "RF", "RH", "T"],
    "LANGUAGE": ["MATH", "STORY", "STORY-MATH"],
    "SOCIAL": ["RANDOM", "TOM", "TOM-RANDOM"],
    "RELATIONAL": ["MATCH", "REL", "REL-MATCH"],
    "EMOTION": ["FACES", "SHAPES", "FACES-SHAPES"],
}
FEATURE_NAMES = [f"{task}:{c}" for task, cs in CONTRASTS.items() for c in cs]


def subject_maps(s3, subject: str, labels: np.ndarray, tmp: Path) -> np.ndarray | None:
    """Return (n_contrasts, 400), or None if any task is missing for this subject."""
    rows = []
    for task, wanted in CONTRASTS.items():
        key = (f"HCP_1200/{subject}/MNINonLinear/Results/tfMRI_{task}/"
               f"tfMRI_{task}_hp200_s2_level2_MSMAll.feat/"
               f"{subject}_tfMRI_{task}_level2_hp200_s2_MSMAll.dscalar.nii")
        dest = tmp / f"{subject}_{task}.dscalar.nii"
        try:
            s3.download_file(hcp._BUCKET, key, str(dest), ExtraArgs={"RequestPayer": "requester"})
            img = nib.load(str(dest))
            data = img.get_fdata(dtype=np.float32)[:, :hcp._N_CORTICAL_TOTAL]
            names = list(img.header.get_axis(0).name)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") not in ("404", "NoSuchKey"):
                raise  # e.g. 403 (credentials): fail loudly instead of marking the subject missing
            return None  # this task's maps are not in the release for this subject
        finally:
            dest.unlink(missing_ok=True)
        prefix, suffix = f"{subject}_tfMRI_{task}_level2_", "_hp200_s2_MSMAll"
        short = [n.replace(prefix, "").replace(suffix, "") for n in names]
        if not set(wanted) <= set(short):
            return None
        rows.append(hcp._parcel_timeseries(data[[short.index(c) for c in wanted]], labels, 400))
    return np.vstack(rows)


def pack() -> None:
    files = sorted(CACHE_DIR.glob("*.npy"))
    feats = np.stack([np.load(p).ravel() for p in files]).astype(np.float32)
    with h5py.File(OUT_H5, "w") as f:
        f.create_dataset("features", data=feats, compression="gzip", compression_opts=4)
        f.create_dataset("subject_ids", data=np.array([p.stem for p in files], dtype="S10"))
        f.create_dataset("contrast_names", data=np.array(FEATURE_NAMES, dtype="S32"))
    print(f"Packed {len(files)} subjects x {feats.shape[1]} features -> {OUT_H5}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--pack-only", action="store_true")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if args.pack_only:
        return pack()

    subjects = load_behaviour().index.tolist()
    skipped_path = CACHE_DIR / "_missing.txt"
    skipped = set(skipped_path.read_text().split()) if skipped_path.exists() else set()
    done = {p.stem for p in CACHE_DIR.glob("*.npy")}
    todo = [s for s in subjects if s not in done and s not in skipped]
    print(f"{len(done)} cached, {len(skipped)} known missing, {len(todo)} to fetch", flush=True)

    labels = hcp._build_schaefer_cifti_mask(400)
    key, secret = os.environ["HCP_ACCESS_KEY"], os.environ["HCP_SECRET_KEY"]

    def work(subject: str) -> tuple[str, bool]:
        with tempfile.TemporaryDirectory() as tmp:
            maps = subject_maps(hcp._s3_client(key, secret), subject, labels, Path(tmp))
        if maps is None:
            return subject, False
        np.save(CACHE_DIR / f"{subject}.npy", maps.astype(np.float32))
        return subject, True

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, s) for s in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Subjects"):
            subject, ok = fut.result()
            if not ok:
                with skipped_path.open("a") as fh:
                    fh.write(subject + "\n")
    pack()


if __name__ == "__main__":
    main()
