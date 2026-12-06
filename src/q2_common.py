"""Shared helpers for Question 2 (and later Q4/Q5): data, folds, metrics, candidate builder.

The fixed split (data/splits/*_idx.csv) and the 5 CV folds of the training split
(data/splits/train_cv5_folds.csv, created in Q1d) are loaded here; the test split
is never loaded by this module.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import PredefinedSplit
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier

from .config import OUTPUTS_DIR, SEED, SPLITS_DIR
from .preprocessing import make_model_pipeline
from .data import load_adult
from .splits import load_splits

MODELS_DIR = OUTPUTS_DIR / "models"
PRED_DIR = OUTPUTS_DIR / "predictions"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_PATH = MODELS_DIR / "q2_final_configs.json"

CLASS_NAMES = ["<=50K", ">50K"]
SCORING = {
    "f1_macro": "f1_macro",
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}
SELECTION_METRIC = "f1_macro"

ESTIMATORS = {
    "DummyClassifier": DummyClassifier,
    "LogisticRegression": LogisticRegression,
    "GaussianNB": GaussianNB,
    "BernoulliNB": BernoulliNB,
    "CategoricalNB": CategoricalNB,
    "KNeighborsClassifier": KNeighborsClassifier,
}


def load_train_val():
    """Return ``Xtr, ytr, Xva, yva`` (y as int numpy arrays). Only the training and validation
    indices are selected; the test rows are never selected or returned."""
    X, y, _ = load_adult()
    s = load_splits()
    return X.iloc[s["train"]], y.iloc[s["train"]].to_numpy(), X.iloc[s["val"]], y.iloc[s["val"]].to_numpy()


def load_cv(train_index: pd.Index) -> PredefinedSplit:
    """The 5 stratified folds of the training split saved in Q1d, aligned by row index."""
    folds = pd.read_csv(SPLITS_DIR / "train_cv5_folds.csv").set_index("row_index")["fold"]
    fold_id = folds.loc[train_index].to_numpy()
    assert len(fold_id) == len(train_index) and (fold_id >= 0).all()
    return PredefinedSplit(fold_id)


def build_candidate(cfg: dict):
    """Rebuild an unfitted pipeline from a config entry of ``q2_final_configs.json``."""
    est = ESTIMATORS[cfg["estimator"]](**cfg["params"])
    return make_model_pipeline(cfg["prep_family"], est, **cfg.get("prep_kwargs", {}))


def load_configs() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def binary_metrics(y, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y, pred),
        "Macro-F1": f1_score(y, pred, average="macro", zero_division=0),
        "Balanced accuracy": balanced_accuracy_score(y, pred),
        "ROC-AUC": roc_auc_score(y, proba),
        "PR-AUC": average_precision_score(y, proba),
        "P(<=50K)": p[0], "R(<=50K)": r[0], "F1(<=50K)": f[0],
        "P(>50K)": p[1], "R(>50K)": r[1], "F1(>50K)": f[1],
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "FPR": fp / (fp + tn), "FNR": fn / (fn + tp),
    }


def random_oversample(idx: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Random oversampling of the minority class *within the given (training) indices*.

    Minority rows are drawn with replacement until both classes have the
    majority-class count. Only ever applied to training rows / training folds.
    """
    rng = np.random.default_rng(seed)
    yi = y[idx]
    classes, counts = np.unique(yi, return_counts=True)
    maj = counts.max()
    parts = [idx]
    for c, n in zip(classes, counts):
        if n < maj:
            parts.append(rng.choice(idx[yi == c], size=maj - n, replace=True))
    return np.concatenate(parts)


__all__ = ["SEED", "CLASS_NAMES", "SCORING", "SELECTION_METRIC", "ESTIMATORS", "CONFIG_PATH",
           "MODELS_DIR", "PRED_DIR", "load_train_val", "load_cv", "build_candidate", "load_configs",
           "binary_metrics", "random_oversample"]
