"""Q3 data: California Housing (sklearn ``fetch_california_housing``) and its own fixed split.

Target ``MedHouseVal`` is in units of 100,000 USD; models are fitted on that
scale and all reported target values / MAE / RMSE are converted to USD
(× ``USD_PER_UNIT``). R² is scale-free.

Split: random 60/20/20 train/validation/test (two-stage ``train_test_split``,
seed 42), stored as row indices in ``data/splits/q3/``. ``load_q3`` returns
train and validation only; the test split is returned only with
``include_test=True``, which is used exclusively by the final evaluation (Q3f).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

from .config import CV_FOLDS, PROCESSED_DIR, RAW_DIR, SEED, SPLITS_DIR

Q3_SPLITS_DIR = SPLITS_DIR / "q3"
Q3_SPLITS_DIR.mkdir(parents=True, exist_ok=True)
Q3_CSV = PROCESSED_DIR / "california_housing.csv"
Q3_META = PROCESSED_DIR / "california_housing_meta.json"

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
TARGET = "MedHouseVal"
USD_PER_UNIT = 100_000
TARGET_CAP = 5.00001          # upper censoring value of MedHouseVal in the source data
FRACTIONS = (0.60, 0.20, 0.20)


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_snapshot(force: bool = False) -> dict:
    if Q3_CSV.exists() and Q3_META.exists() and not force:
        return json.loads(Q3_META.read_text(encoding="utf-8"))
    from sklearn.datasets import fetch_california_housing

    b = fetch_california_housing(as_frame=True, data_home=str(RAW_DIR / "sklearn"))
    df = b.frame[FEATURES + [TARGET]]
    df.to_csv(Q3_CSV, index=False, float_format="%.10g")
    meta = {"source": "sklearn.datasets.fetch_california_housing (StatLib, 1990 U.S. census; Pace & Barry, 1997)",
            "n_rows": int(len(df)), "target": TARGET, "target_unit": "100,000 USD",
            "sha256": _sha256(Q3_CSV)}
    Q3_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_full() -> pd.DataFrame:
    build_snapshot()
    return pd.read_csv(Q3_CSV)


def create_split(force: bool = False) -> dict[str, np.ndarray]:
    meta_path = Q3_SPLITS_DIR / "split_meta.json"
    if meta_path.exists() and not force:
        return _load_indices()
    df = load_full()
    idx = np.arange(len(df))
    dev, test = train_test_split(idx, test_size=FRACTIONS[2], random_state=SEED)
    train, val = train_test_split(dev, test_size=FRACTIONS[1] / (FRACTIONS[0] + FRACTIONS[1]), random_state=SEED)
    splits = {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}
    for k, v in splits.items():
        pd.DataFrame({"row_index": v}).to_csv(Q3_SPLITS_DIR / f"{k}_idx.csv", index=False)
    # 5-fold KFold assignment of the training split (shared by every Q3 CV)
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    fold = np.empty(len(splits["train"]), dtype=int)
    for k, (_, te) in enumerate(kf.split(splits["train"])):
        fold[te] = k
    pd.DataFrame({"row_index": splits["train"], "fold": fold}).to_csv(Q3_SPLITS_DIR / "train_kfold5.csv", index=False)
    meta_path.write_text(json.dumps({
        "seed": SEED, "method": "random two-stage train_test_split: 20% test, then 25% of the rest as validation",
        "sizes": {k: int(len(v)) for k, v in splits.items()},
        "cv": f"KFold(n_splits={CV_FOLDS}, shuffle=True, random_state={SEED}) on the training split",
        "dataset_file": "data/processed/california_housing.csv", "dataset_sha256": _sha256(Q3_CSV)}, indent=2),
        encoding="utf-8")
    return splits


def _load_indices() -> dict[str, np.ndarray]:
    meta = json.loads((Q3_SPLITS_DIR / "split_meta.json").read_text(encoding="utf-8"))
    if meta["dataset_sha256"] != _sha256(Q3_CSV):
        raise RuntimeError("california_housing.csv does not match the hash stored with the Q3 split")
    return {k: pd.read_csv(Q3_SPLITS_DIR / f"{k}_idx.csv")["row_index"].to_numpy() for k in ("train", "val", "test")}


def load_q3(include_test: bool = False) -> dict:
    """``{"train": (X, y), "val": (X, y)}`` (+ ``"test"`` only if ``include_test``). y in 100k USD."""
    df = load_full()
    idx = _load_indices()
    names = ("train", "val", "test") if include_test else ("train", "val")
    return {k: (df.iloc[idx[k]][FEATURES], df.iloc[idx[k]][TARGET].to_numpy()) for k in names}


def load_cv():
    """The saved 5-fold KFold of the training split as a PredefinedSplit."""
    from sklearn.model_selection import PredefinedSplit

    folds = pd.read_csv(Q3_SPLITS_DIR / "train_kfold5.csv")
    train_idx = _load_indices()["train"]
    assert np.array_equal(folds["row_index"].to_numpy(), train_idx)
    return PredefinedSplit(folds["fold"].to_numpy())
