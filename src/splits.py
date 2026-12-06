"""Fixed, stratified 60/20/20 train/validation/test split shared by Q1, Q2, Q4, Q5.

The split is created once with ``SEED`` and saved to ``data/splits/`` as row
indices into ``data/processed/adult.csv``; later questions only *load* it.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import SEED, SPLIT_FRACTIONS, SPLITS_DIR
from .data import dataset_hash, load_adult

SPLIT_NAMES = ("train", "val", "test")


def three_way_split(
    y: np.ndarray | pd.Series,
    seed: int = SEED,
    stratify: bool = True,
    fractions: tuple[float, float, float] = SPLIT_FRACTIONS,
) -> dict[str, np.ndarray]:
    """Two-stage split of row positions: (train+val | test), then (train | val)."""
    y = np.asarray(y)
    idx = np.arange(len(y))
    f_train, f_val, f_test = fractions
    dev_idx, test_idx = train_test_split(
        idx, test_size=f_test, random_state=seed, stratify=y if stratify else None
    )
    val_rel = f_val / (f_train + f_val)
    train_idx, val_idx = train_test_split(
        dev_idx, test_size=val_rel, random_state=seed, stratify=y[dev_idx] if stratify else None
    )
    return {"train": np.sort(train_idx), "val": np.sort(val_idx), "test": np.sort(test_idx)}


def create_and_save_splits(force: bool = False) -> dict[str, np.ndarray]:
    meta_path = SPLITS_DIR / "split_meta.json"
    if meta_path.exists() and not force:
        return load_splits()
    X, y, _ = load_adult()
    splits = three_way_split(y.values, seed=SEED, stratify=True)
    for name, ix in splits.items():
        pd.DataFrame({"row_index": ix}).to_csv(SPLITS_DIR / f"{name}_idx.csv", index=False)
    meta = {
        "seed": SEED,
        "method": "stratified two-stage train_test_split: 20% test, then 25% of the rest as validation",
        "fractions": dict(zip(SPLIT_NAMES, SPLIT_FRACTIONS)),
        "sizes": {k: int(len(v)) for k, v in splits.items()},
        "positives": {k: int(y.values[v].sum()) for k, v in splits.items()},
        "dataset_file": "data/processed/adult.csv",
        "dataset_sha256": dataset_hash(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return splits


def load_splits(verify: bool = True) -> dict[str, np.ndarray]:
    meta = json.loads((SPLITS_DIR / "split_meta.json").read_text(encoding="utf-8"))
    if verify and meta["dataset_sha256"] != dataset_hash():
        raise RuntimeError("data/processed/adult.csv does not match the hash stored with the splits")
    out = {n: pd.read_csv(SPLITS_DIR / f"{n}_idx.csv")["row_index"].to_numpy() for n in SPLIT_NAMES}
    all_idx = np.concatenate(list(out.values()))
    assert len(np.unique(all_idx)) == len(all_idx), "split indices overlap"
    return out


def get_split_data():
    """Convenience accessor used by all later questions.

    Returns ``{"train": (X, y), "val": (X, y), "test": (X, y)}``. The pandas
    index keeps the original row number of ``data/processed/adult.csv``.
    """
    X, y, _ = load_adult()
    splits = load_splits()
    return {k: (X.iloc[v], y.iloc[v]) for k, v in splits.items()}
