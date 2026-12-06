"""Project-wide configuration: seed, paths and dataset schema."""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED: int = 42  # global seed used by every experiment in this project

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
OUTPUTS_DIR = ROOT / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORT_DIR = ROOT / "report"
REPORT_GENERATED_DIR = REPORT_DIR / "generated"

for _d in (RAW_DIR, PROCESSED_DIR, SPLITS_DIR, TABLES_DIR, FIGURES_DIR, REPORT_GENERATED_DIR):
    _d.mkdir(parents=True, exist_ok=True)

REPO_URL = "https://github.com/kbarisozkan/Take-Home-Midterm"

# ---------------------------------------------------------------------------
# Dataset: UCI Adult (Census Income), OpenML id 1590, version 2
# ---------------------------------------------------------------------------
OPENML_NAME = "adult"
OPENML_VERSION = 2
TARGET_RAW = "class"           # original target column name in OpenML
TARGET = "income_gt_50k"       # binary target used in this project (1 = ">50K")
POSITIVE_LABEL = ">50K"

NUMERIC_FEATURES = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]
CATEGORICAL_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Split proportions (train / validation / test)
SPLIT_FRACTIONS = (0.60, 0.20, 0.20)

# Cross-validation used for all development-time comparisons on the training split
CV_FOLDS = 5
