"""
Shared data loading for the HCP validation experiment.

Question: does conditioning on a person's connectome predict that person's
real behavior better than conditioning on their measured personality, or on
demographics alone?  Every prediction is scored against the real HCP subject.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "data" / "hcp" / "HCP_YA_subjects_2026_04_04_17_01_05.csv"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

NEO_COLS = ["NEOFAC_O", "NEOFAC_C", "NEOFAC_E", "NEOFAC_A", "NEOFAC_N"]
NEO_NAMES = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]

# Description text is kept exactly as run (British spelling); it is part of every cached prompt.
# column -> (family, description shown to the LLM). Higher score = more of the
# thing described, in every case.
TARGETS: dict[str, tuple[str, str]] = {
    # NIH Toolbox Emotion battery (self-report)
    "Loneliness_Unadj":  ("self_report", "Loneliness: how often they feel alone or left out"),
    "Friendship_Unadj":  ("self_report", "Friendship: perceived availability of friends to interact with"),
    "PercHostil_Unadj":  ("self_report", "Perceived hostility: how often others argue with, criticise or yell at them"),
    "PercReject_Unadj":  ("self_report", "Perceived rejection: how often others ignore them or don't care about them"),
    "EmotSupp_Unadj":    ("self_report", "Emotional support: having people who listen and care"),
    "InstruSupp_Unadj":  ("self_report", "Instrumental support: having people who help with practical tasks"),
    "PercStress_Unadj":  ("self_report", "Perceived stress over the past month"),
    "LifeSatisf_Unadj":  ("self_report", "General life satisfaction"),
    "MeanPurp_Unadj":    ("self_report", "Sense of meaning and purpose in life"),
    "PosAffect_Unadj":   ("self_report", "Positive affect: feelings of happiness, joy, enthusiasm in the past week"),
    "Sadness_Unadj":     ("self_report", "Sadness: low mood and negative views of self in the past week"),
    "FearAffect_Unadj":  ("self_report", "Fear affect: anxiety and worry in the past week"),
    "AngAffect_Unadj":   ("self_report", "Anger affect: feeling angry or irritable in the past week"),
    "AngAggr_Unadj":     ("self_report", "Physical aggression: tendency to hit or threaten when provoked"),
    "SelfEff_Unadj":     ("self_report", "Self-efficacy: confidence in handling problems"),
    "PSQI_Score":        ("self_report", "Poor sleep quality (Pittsburgh Sleep Quality Index; higher = worse sleep)"),
    # Performance measured by task, not questionnaire
    "DDisc_AUC_200":     ("behaviour", "Patience for money: willingness to wait for a delayed $200 rather than take less now (delay-discounting area under curve)"),
    "DDisc_AUC_40K":     ("behaviour", "Patience for money: willingness to wait for a delayed $40,000 rather than take less now (delay-discounting area under curve)"),
    "ER40_CR":           ("behaviour", "Emotion recognition accuracy: correctly identifying emotions from 40 face photographs"),
    "PMAT24_A_CR":       ("behaviour", "Fluid intelligence: correct answers on a Raven-style matrix reasoning test"),
    "PicSeq_Unadj":      ("behaviour", "Episodic memory: recalling the order of a sequence of pictures"),
    "ListSort_Unadj":    ("behaviour", "Working memory: holding and re-ordering lists of items in mind"),
    "CardSort_Unadj":    ("behaviour", "Cognitive flexibility: speed and accuracy when the sorting rule keeps switching"),
    "Flanker_Unadj":     ("behaviour", "Inhibitory control: responding to a target while ignoring distracting arrows"),
    "IWRD_TOT":          ("behaviour", "Verbal memory: correctly recognising previously shown words"),
    "VSPLOT_TC":         ("behaviour", "Spatial orientation: correctly judging the angle of lines"),
    "SCPT_SEN":          ("behaviour", "Sustained attention: proportion of targets detected in a long, repetitive task"),
}

# Measures the connectome decoder may describe a person with. Never scored as targets.
ANCHORS: dict[str, str] = {
    "PicVocab_Unadj": "Vocabulary",
    "ReadEng_Unadj": "Reading",
    "ProcSpeed_Unadj": "Processing speed",
}
ANCHOR_COLS = list(ANCHORS)
TARGET_COLS = list(TARGETS)
AGE_BANDS = ["22-25", "26-30", "31-35", "36+"]


def load_behaviour() -> pd.DataFrame:
    """Subjects with complete demographics, NEO-FFI, anchors and all targets."""
    df = pd.read_csv(CSV_PATH, low_memory=False,
                     usecols=["Subject", "Gender", "Age", "3T_RS-fMRI_Count"] + NEO_COLS + ANCHOR_COLS + TARGET_COLS)
    df["Subject"] = df["Subject"].astype(str)
    df = df.dropna(subset=["Gender", "Age"] + NEO_COLS + ANCHOR_COLS + TARGET_COLS).set_index("Subject")
    return df


def load_fc(h5_path: Path) -> tuple[list[str], np.ndarray]:
    """Return (subject ids, edge matrix of shape (n, 79800))."""
    with h5py.File(h5_path, "r") as f:
        ids = [s.decode() if isinstance(s, bytes) else str(s) for s in f["subject_ids"][:]]
        fc = f["fc_matrices"][:]
    iu = np.triu_indices(fc.shape[1], k=1)
    return ids, np.stack([m[iu] for m in fc]).astype(np.float32)


def percentile_rank(x: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Percentile rank (0-100) within the sample."""
    return (x.rank(pct=True) * 100).round(0)


def demo_features(df: pd.DataFrame) -> np.ndarray:
    gender = (df["Gender"] == "F").astype(float).to_numpy()[:, None]
    age = np.stack([(df["Age"] == b).astype(float).to_numpy() for b in AGE_BANDS[1:]], axis=1)
    return np.hstack([gender, age])
