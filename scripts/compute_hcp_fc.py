"""
Compute Schaefer-400 functional connectivity matrices from HCP S3 data.

Downloads the preprocessed resting-state fMRI cifti files for each subject
from HCP S3, applies the Schaefer 400 parcellation in grayordinate space,
and saves a single HDF5 file of FC matrices ready for personality decoder training.

Usage
-----
    python scripts/compute_hcp_fc.py \
        --personality-csv data/hcp/unrestricted_hcp_behavior.csv \
        --aws-key "$HCP_ACCESS_KEY" \
        --aws-secret "$HCP_SECRET_KEY" \
        --n-subjects 200 \
        --out data/hcp/HCP_FC_Schaefer400_7Net.h5

Notes
-----
- Each subject downloads about 1.75 GB (4 REST runs of about 440 MB each).
  Use --n-subjects to limit to a manageable subset for testing.
- Uses 4 resting-state runs (REST1_LR, REST1_RL, REST2_LR, REST2_RL)
  and averages FC across runs for each subject.
- Requires: boto3, h5py, nibabel, numpy, pandas, python-dotenv, requests, tqdm
"""

from __future__ import annotations

import argparse
import logging
import os
import tempfile
from pathlib import Path

import boto3
import h5py
import nibabel as nib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-25s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger("compute_hcp_fc")

# HCP S3 bucket
_BUCKET = "hcp-openaccess"
_REGION = "us-east-1"

# Preprocessed resting-state run names
_REST_RUNS = [
    "rfMRI_REST1_LR",
    "rfMRI_REST1_RL",
    "rfMRI_REST2_LR",
    "rfMRI_REST2_RL",
]
_CIFTI_SUFFIX = "_Atlas_MSMAll_hp2000_clean.dtseries.nii"

# CIFTI grayordinate structure:
# First 29,696 = left cortex, next 29,716 = right cortex (total 59,412 cortical)
# Subcortical follows — we only use cortical here.
_N_CORTICAL_LEFT  = 29_696
_N_CORTICAL_RIGHT = 29_716
_N_CORTICAL_TOTAL = _N_CORTICAL_LEFT + _N_CORTICAL_RIGHT

# Big Five columns
_NEO_COLS = ["NEOFAC_O", "NEOFAC_C", "NEOFAC_E", "NEOFAC_A", "NEOFAC_N"]


def _s3_client(access_key: str, secret_key: str):
    return boto3.client(
        "s3",
        region_name=_REGION,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
    )


def _download_run(
    s3, subject: str, run: str, dest_dir: Path
) -> Path | None:
    """Download a single resting-state cifti file from S3."""
    key = (
        f"HCP_1200/{subject}/MNINonLinear/Results/{run}/"
        f"{run}{_CIFTI_SUFFIX}"
    )
    dest = dest_dir / f"{subject}_{run}.dtseries.nii"
    try:
        s3.download_file(
            _BUCKET, key, str(dest),
            ExtraArgs={"RequestPayer": "requester"},
        )
        return dest
    except Exception as e:
        logger.warning("  Skipping %s %s: %s", subject, run, e)
        return None


def _load_cifti_cortical(fpath: Path) -> np.ndarray:
    """
    Load a CIFTI dtseries file and return only cortical grayordinates.

    Returns
    -------
    np.ndarray
        Shape (n_timepoints, n_cortical) — cortical BOLD timeseries.
    """
    img = nib.load(str(fpath))
    data = img.get_fdata(dtype=np.float32)  # (n_timepoints, n_grayordinates)
    return data[:, :_N_CORTICAL_TOTAL]


def _build_schaefer_cifti_mask(n_parcels: int = 400) -> np.ndarray:
    """
    Build a parcel label vector for HCP CIFTI grayordinates using the
    Schaefer parcellation in fsLR32k space (matches HCP preprocessed data).

    Downloads the dlabel.nii file from the CBIG GitHub if not cached locally.

    Returns
    -------
    np.ndarray
        Shape (n_cortical,) — integer parcel labels (0 = unassigned).
    """
    cache = Path.home() / ".cache" / "llm-persona-behavior" / "schaefer_cifti"
    cache.mkdir(parents=True, exist_ok=True)
    label_file = cache / f"Schaefer2018_{n_parcels}Parcels_7Networks_order.dlabel.nii"

    if not label_file.exists():
        import requests
        base = (
            "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/"
            "stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/"
            "Parcellations/HCP/fslr32k/cifti/"
        )
        url = base + label_file.name
        logger.info("Downloading Schaefer CIFTI parcellation from CBIG …")
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        label_file.write_bytes(r.content)

    img = nib.load(str(label_file))
    # dlabel has shape (1, n_grayordinates); values are parcel indices
    labels = np.array(img.get_fdata()).flatten()[:_N_CORTICAL_TOTAL].astype(int)
    return labels


def _parcel_timeseries(ts: np.ndarray, labels: np.ndarray, n_parcels: int) -> np.ndarray:
    """
    Average BOLD timeseries within each Schaefer parcel.

    Parameters
    ----------
    ts : np.ndarray
        Shape (n_timepoints, n_cortical).
    labels : np.ndarray
        Shape (n_cortical,) — parcel indices (1-indexed; 0 = unassigned).
    n_parcels : int

    Returns
    -------
    np.ndarray
        Shape (n_timepoints, n_parcels).
    """
    out = np.zeros((ts.shape[0], n_parcels), dtype=np.float32)
    for p in range(1, n_parcels + 1):
        mask = labels == p
        if mask.any():
            out[:, p - 1] = ts[:, mask].mean(axis=1)
    return out


def _fc_matrix(parcel_ts: np.ndarray) -> np.ndarray:
    """Compute Fisher-z-transformed Pearson FC matrix."""
    # Demean
    ts = parcel_ts - parcel_ts.mean(axis=0, keepdims=True)
    std = ts.std(axis=0)
    std[std == 0] = 1.0
    ts /= std
    n_t = ts.shape[0]
    r = (ts.T @ ts) / (n_t - 1)
    np.fill_diagonal(r, 0.0)
    z = np.arctanh(np.clip(r, -0.9999, 0.9999)).astype(np.float32)
    np.fill_diagonal(z, 0.0)
    return z


def compute_subject_fc(
    s3,
    subject: str,
    parcel_labels: np.ndarray,
    n_parcels: int,
    tmpdir: Path,
) -> np.ndarray | None:
    """
    Download all REST runs for *subject*, compute per-run FC, return mean FC.

    Returns None if no runs could be downloaded.
    """
    run_fcs: list[np.ndarray] = []

    for run in _REST_RUNS:
        fpath = _download_run(s3, subject, run, tmpdir)
        if fpath is None:
            continue
        try:
            ts = _load_cifti_cortical(fpath)
            parcel_ts = _parcel_timeseries(ts, parcel_labels, n_parcels)
            fc = _fc_matrix(parcel_ts)
            run_fcs.append(fc)
        except Exception as e:
            logger.warning("  FC computation failed for %s %s: %s", subject, run, e)
        finally:
            fpath.unlink(missing_ok=True)  # free disk space immediately

    if not run_fcs:
        return None

    return np.stack(run_fcs).mean(axis=0)  # mean FC across available runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute HCP FC matrices from S3")
    parser.add_argument("--personality-csv", type=Path, required=True)
    parser.add_argument("--aws-key",    default=os.environ.get("HCP_ACCESS_KEY", ""))
    parser.add_argument("--aws-secret", default=os.environ.get("HCP_SECRET_KEY", ""))
    parser.add_argument("--n-subjects", type=int, default=None,
                        help="Limit to first N subjects (for testing)")
    parser.add_argument("--n-parcels",  type=int, default=400)
    parser.add_argument("--out", type=Path,
                        default=Path("data/hcp/HCP_FC_Schaefer400_7Net.h5"))
    args = parser.parse_args()

    if not args.aws_key or not args.aws_secret:
        raise ValueError("Provide --aws-key and --aws-secret (or set HCP_ACCESS_KEY / HCP_SECRET_KEY env vars).")

    # ── Load personality CSV ──────────────────────────────────────────────────
    df = pd.read_csv(args.personality_csv, usecols=["Subject"] + _NEO_COLS)
    df = df.dropna(subset=_NEO_COLS)
    df["Subject"] = df["Subject"].astype(str)
    subjects = df["Subject"].tolist()
    if args.n_subjects:
        subjects = subjects[:args.n_subjects]
    logger.info("Processing %d subjects with complete Big Five data.", len(subjects))

    # ── Schaefer parcellation in CIFTI space ──────────────────────────────────
    logger.info("Loading Schaefer %d parcellation in fsLR32k space …", args.n_parcels)
    parcel_labels = _build_schaefer_cifti_mask(args.n_parcels)

    # ── S3 client ─────────────────────────────────────────────────────────────
    s3 = _s3_client(args.aws_key, args.aws_secret)

    # ── Compute FC matrices ───────────────────────────────────────────────────
    args.out.parent.mkdir(parents=True, exist_ok=True)
    good_subjects: list[str] = []
    fc_matrices: list[np.ndarray] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for subject in tqdm(subjects, desc="Subjects"):
            fc = compute_subject_fc(s3, subject, parcel_labels, args.n_parcels, tmp)
            if fc is not None:
                good_subjects.append(subject)
                fc_matrices.append(fc)
                logger.debug("  %s: FC computed.", subject)

    logger.info("Successfully computed FC for %d / %d subjects.", len(good_subjects), len(subjects))

    # ── Save HDF5 ─────────────────────────────────────────────────────────────
    with h5py.File(args.out, "w") as f:
        f.create_dataset(
            "fc_matrices",
            data=np.stack(fc_matrices).astype(np.float32),
            compression="gzip", compression_opts=4,
        )
        f.create_dataset(
            "subject_ids",
            data=np.array(good_subjects, dtype="S10"),
        )
    logger.info("Saved %d FC matrices → %s", len(good_subjects), args.out)


if __name__ == "__main__":
    main()
