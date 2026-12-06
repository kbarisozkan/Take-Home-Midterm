"""Loading the UCI Adult dataset (OpenML id 1590, version 2).

The processed snapshot ``data/processed/adult.csv`` fixes the row order, so the
split indices saved in ``data/splits/`` always refer to the same rows. Its
SHA-256 hash is stored with the splits and verified on load.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    OPENML_NAME,
    OPENML_VERSION,
    POSITIVE_LABEL,
    PROCESSED_DIR,
    RAW_DIR,
    TARGET,
    TARGET_RAW,
)

PROCESSED_CSV = PROCESSED_DIR / "adult.csv"
META_JSON = PROCESSED_DIR / "adult_meta.json"


def _fetch_openml() -> tuple[pd.DataFrame, dict]:
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(
        OPENML_NAME,
        version=OPENML_VERSION,
        as_frame=True,
        data_home=str(RAW_DIR / "openml"),
    )
    meta = {
        "source": "OpenML",
        "openml_id": int(bunch.details["id"]),
        "openml_version": int(bunch.details["version"]),
        "url": getattr(bunch, "url", "https://www.openml.org/d/1590"),
        "original": "UCI Machine Learning Repository, Adult (Census Income), "
                    "https://archive.ics.uci.edu/dataset/2/adult",
    }
    return bunch.frame.copy(), meta


def _clean(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = frame.copy()
    info: dict = {}
    for col in CATEGORICAL_FEATURES + [TARGET_RAW]:
        s = df[col].astype(object)
        s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
        n_q = int((s == "?").sum())
        info[f"question_marks_{col}"] = n_q
        df[col] = s.replace("?", np.nan)  # '?' -> NaN
    raw_labels = sorted(df[TARGET_RAW].dropna().unique().tolist())
    info["raw_target_values"] = raw_labels
    # The original UCI test file uses '>50K.' / '<=50K.'; normalise just in case.
    labels = df[TARGET_RAW].str.rstrip(".")
    df[TARGET] = (labels == POSITIVE_LABEL).astype(int)
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[ALL_FEATURES + [TARGET_RAW, TARGET]]
    return df, info


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_processed_snapshot(force: bool = False) -> dict:
    """Download (or read cached) Adult and write the processed CSV snapshot."""
    if PROCESSED_CSV.exists() and META_JSON.exists() and not force:
        return json.loads(META_JSON.read_text(encoding="utf-8"))
    frame, meta = _fetch_openml()
    df, info = _clean(frame)
    df.to_csv(PROCESSED_CSV, index=False)
    meta.update(info)
    meta["n_rows"] = int(len(df))
    meta["sha256"] = _sha256(PROCESSED_CSV)
    META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_adult() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return ``(X, y, df)``: features, binary target (1 = >50K) and the full frame.

    Missing values (originally '?') are ``np.nan``; categorical columns are
    ``object`` dtype so scikit-learn imputers/encoders handle them uniformly.
    """
    build_processed_snapshot()
    df = pd.read_csv(PROCESSED_CSV, keep_default_na=False, na_values=[""])
    for col in CATEGORICAL_FEATURES + [TARGET_RAW]:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    X = df[ALL_FEATURES].copy()
    y = df[TARGET].astype(int).copy()
    return X, y, df


def dataset_hash() -> str:
    return _sha256(PROCESSED_CSV)
