"""Q1e – Experimental-protocol diagram (PNG + PDF), drawn with matplotlib.

Split sizes are read from data/splits/split_meta.json so the figure always
matches the saved split.
"""
from __future__ import annotations

import json

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .config import CV_FOLDS, SEED, SPLITS_DIR
from .data import PROCESSED_DIR
from .plotting import NEUTRAL, SERIES, TEXT_PRIMARY, TEXT_SECONDARY, apply_style, plt, save_figure

FILL_NEUTRAL = "#f4f4f4"
FILL_TRAIN = "#e3effc"
FILL_VAL = "#e3f6f1"
FILL_TEST = "#fde9df"
VAL_EDGE = SERIES[2]


def _box(ax, x, y, w, h, title, body="", fc=FILL_NEUTRAL, ec=NEUTRAL, lw=1.2, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8.6,
            fontweight="bold", color=TEXT_PRIMARY)
    if body:
        ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=7.2,
                color=TEXT_SECONDARY, linespacing=1.35)


def _arrow(ax, p, q, ls="-", color=TEXT_SECONDARY, text=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=1.1, color=color,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if text:
        ax.text((p[0] + q[0]) / 2 + 0.8, (p[1] + q[1]) / 2, text, fontsize=6.8, color=color,
                ha="left", va="center", style="italic")


def run():
    meta = json.loads((SPLITS_DIR / "split_meta.json").read_text(encoding="utf-8"))
    dmeta = json.loads((PROCESSED_DIR / "adult_meta.json").read_text(encoding="utf-8"))
    s = meta["sizes"]
    n = sum(s.values())

    apply_style()
    fig, ax = plt.subplots(figsize=(11, 8.2))
    ax.set_xlim(0, 110)
    ax.set_ylim(9, 100)
    ax.axis("off")

    # Row 1 – data
    _box(ax, 2, 86, 32, 12, "1. Raw data",
         f"UCI Adult via OpenML id {dmeta['openml_id']} v{dmeta['openml_version']}\n"
         f"n = {n:,} rows, 14 features, binary target")
    _box(ax, 40, 86, 32, 12, "2. Cleaning + audit (Q1a)",
         "'?' → NaN, target → {0,1}; no fitting\nsnapshot adult.csv + SHA-256 hash\naudit tables (missing, duplicates, anomalies)")
    _box(ax, 78, 86, 30, 12, "3. Fixed split (Q1b)",
         f"stratified 60/20/20, seed = {SEED}\nindices saved in data/splits/\nreused by Q1, Q2, Q4, Q5")
    _arrow(ax, (34.8, 92), (39.2, 92))
    _arrow(ax, (72.8, 92), (77.2, 92))

    # Row 2 – partitions
    _box(ax, 2, 66, 32, 13, f"Training split  (n = {s['train']:,}, 60%)",
         "the only data used to fit transformations\nand models during development",
         fc=FILL_TRAIN, ec=SERIES[0], lw=1.6)
    _box(ax, 40, 66, 32, 13, f"Validation split  (n = {s['val']:,}, 20%)",
         "model / hyperparameter selection,\nerror analysis, robustness, bootstrap",
         fc=FILL_VAL, ec=VAL_EDGE, lw=1.6)
    _box(ax, 78, 66, 30, 13, f"Test split  (n = {s['test']:,}, 20%)",
         "LOCKED during development\nopened once at the very end",
         fc=FILL_TEST, ec=SERIES[1], lw=1.8)
    # distributor: from the split box down to a bus line, then into each partition
    ax.plot([93, 93], [85.4, 82.6], color=TEXT_SECONDARY, lw=1.1)
    ax.plot([18, 93], [82.6, 82.6], color=TEXT_SECONDARY, lw=1.1)
    for x_to in (18, 56, 93):
        _arrow(ax, (x_to, 82.6), (x_to, 79.6))

    # Row 3 – development
    _box(ax, 2, 33, 32, 27, f"4. Stratified {CV_FOLDS}-fold CV (training split)",
         f"StratifiedKFold(shuffle, seed {SEED}), identical folds\nfor every candidate\n\n"
         "Pipeline fitted on training folds only:\n"
         "ColumnTransformer\n  numeric: impute → scale (family-specific)\n"
         "  categorical: impute → one-hot (ignore unknown)\n"
         "→ [feature selection] → model\n\n"
         "Q1c, Q1d (leakage demo), Q2b, Q4, Q5a",
         fc=FILL_TRAIN, ec=SERIES[0])
    _box(ax, 40, 33, 32, 27, "5. Validation-based decisions",
         "pipelines fitted on the training split,\nscored on the validation split\n\n"
         "• choose hyperparameters / candidates\n• ≥10 misclassified examples (Q2e)\n"
         "• permutation importance (Q4e)\n• corruption study (Q5b)\n• paired bootstrap CI (Q5c)\n\n"
         "never uses test labels",
         fc=FILL_VAL, ec=VAL_EDGE)
    _box(ax, 78, 33, 25, 27, "6. Freeze (Q5d–e)",
         "hyperparameters,\npreprocessing, thresholds\nand selection rule\nfixed and recorded\n\n"
         "multi-criteria table +\nweight sensitivity\nanalysis\n(no test information)",
         fc=FILL_NEUTRAL, ec=NEUTRAL)
    _arrow(ax, (18, 65.4), (18, 60.6))
    _arrow(ax, (56, 65.4), (56, 60.6))
    _arrow(ax, (34.8, 46), (39.2, 46), text=None)
    _arrow(ax, (72.8, 46), (77.2, 46))

    # Row 4 – final evaluation
    _box(ax, 58, 12, 50, 13, "7. Single final evaluation on the test split (Q5e)",
         "all frozen candidates evaluated once; metrics reported as-is;\n"
         "no re-tuning or re-selection after this step",
         fc=FILL_TEST, ec=SERIES[1], lw=1.6)
    _arrow(ax, (90.5, 32.4), (90.5, 25.6))
    _arrow(ax, (106, 65.4), (106, 25.6), ls="--", color=SERIES[1], text=None)
    ax.text(106.8, 46, "test labels\nused only here", fontsize=6.8, color=SERIES[1], rotation=90,
            ha="left", va="center", style="italic")

    # Separate protocol for Q3
    _box(ax, 2, 12, 50, 13, "Q3 (regression) – separate dataset, same rules",
         "own leakage-safe train/validation/test split (seed 42),\n"
         "scaling inside pipelines, CV for Ridge/Lasso strength,\n"
         "test set evaluated once at the end",
         fc="white", ec=NEUTRAL, ls="--")

    ax.text(55, 99.5, "Experimental protocol (Questions 1–5)", ha="center", va="bottom",
            fontsize=11, color=TEXT_PRIMARY, fontweight="bold")
    return save_figure(fig, "q1e_protocol_diagram")


if __name__ == "__main__":
    print(run())
