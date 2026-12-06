"""Q1b – Fixed stratified 60/20/20 split and stratified-vs-random sampling study.

Outputs (CSV + LaTeX):
  q1b_split_sizes             exact sizes / class counts of the fixed split (seed 42)
  q1b_seed42_deviation        stratified vs random at seed 42: class-proportion deviations
  q1b_multiseed_deviation     summary over many seeds (deviation in percentage points)
  q1b_sample_size_deviation   deviation vs. dataset size (sub-samples of Adult)
  q1b_split_overlap           duplicate feature vectors shared across splits
Figure: q1b_stratified_vs_random (PNG + PDF).
Raw per-seed results: q1b_multiseed_raw.csv, q1b_sample_size_raw.csv.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .config import ALL_FEATURES, SEED, TABLES_DIR
from .data import load_adult
from .plotting import SERIES, TEXT_SECONDARY, apply_style, plt, save_figure
from .splits import SPLIT_NAMES, create_and_save_splits, three_way_split
from .utils import save_table

N_SEEDS = 1000                       # seeds for the multi-seed study
SAMPLE_SIZES = (200, 500, 1000, 2000, 5000, 10000)  # plus the full data set
N_SEEDS_SIZE = 500                   # seeds per sample size
METHODS = ("stratified", "random")


def _seed_list(n: int, base: int = SEED) -> np.ndarray:
    """Deterministic list of seeds derived from the global seed."""
    return np.random.default_rng(base).choice(10**6, size=n, replace=False)


def _deviations(y: np.ndarray, splits: dict[str, np.ndarray]) -> dict[str, float]:
    p = y.mean()
    return {k: 100 * (y[v].mean() - p) for k, v in splits.items()}  # percentage points


def split_size_table(y: np.ndarray, splits: dict[str, np.ndarray]) -> pd.DataFrame:
    n = len(y)
    rows = []
    for name in SPLIT_NAMES:
        ix = splits[name]
        pos = int(y[ix].sum())
        rows.append({
            "Split": name, "n": len(ix), "Share (%)": round(100 * len(ix) / n, 3),
            "<=50K (n)": len(ix) - pos, ">50K (n)": pos,
            ">50K rate (%)": round(100 * pos / len(ix), 4),
            "Deviation from full (pp)": round(100 * (pos / len(ix) - y.mean()), 4),
        })
    pos = int(y.sum())
    rows.append({"Split": "full", "n": n, "Share (%)": 100.0, "<=50K (n)": n - pos, ">50K (n)": pos,
                 ">50K rate (%)": round(100 * y.mean(), 4), "Deviation from full (pp)": 0.0})
    return pd.DataFrame(rows)


def seed42_table(y: np.ndarray) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        sp = three_way_split(y, seed=SEED, stratify=(method == "stratified"))
        dev = _deviations(y, sp)
        for name in SPLIT_NAMES:
            rows.append({"Method": method, "Split": name, "n": len(sp[name]),
                         ">50K (n)": int(y[sp[name]].sum()),
                         ">50K rate (%)": round(100 * y[sp[name]].mean(), 4),
                         "Deviation (pp)": round(dev[name], 4),
                         "|Deviation| (pp)": round(abs(dev[name]), 4)})
    return pd.DataFrame(rows)


def multiseed_study(y: np.ndarray, seeds: np.ndarray) -> pd.DataFrame:
    recs = []
    for s in seeds:
        for method in METHODS:
            sp = three_way_split(y, seed=int(s), stratify=(method == "stratified"))
            for name, d in _deviations(y, sp).items():
                recs.append({"seed": int(s), "method": method, "split": name, "deviation_pp": d})
    return pd.DataFrame(recs)


def summarise_multiseed(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.assign(abs_dev=raw["deviation_pp"].abs())
    per_seed_max = (raw.groupby(["method", "seed"])["abs_dev"].max().reset_index()
                    .assign(split="max over splits"))
    both = pd.concat([raw[["method", "seed", "split", "abs_dev"]], per_seed_max], ignore_index=True)
    order = {"train": 0, "val": 1, "test": 2, "max over splits": 3}
    out = (both.groupby(["method", "split"])["abs_dev"]
           .agg(mean="mean", std="std", median="median",
                p95=lambda s: s.quantile(0.95), max="max",
                share_gt_0_5=lambda s: 100 * (s > 0.5).mean(),
                share_gt_1=lambda s: 100 * (s > 1.0).mean())
           .reset_index())
    out["_o"] = out["split"].map(order)
    out = out.sort_values(["method", "_o"], ascending=[False, True]).drop(columns="_o")
    return out.rename(columns={
        "method": "Method", "split": "Split", "mean": "Mean |dev| (pp)", "std": "SD (pp)",
        "median": "Median (pp)", "p95": "95th pct (pp)", "max": "Max (pp)",
        "share_gt_0_5": "Seeds >0.5pp (%)", "share_gt_1": "Seeds >1pp (%)"})


def sample_size_study(y_full: np.ndarray, sizes, n_seeds: int) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    seeds = _seed_list(n_seeds, base=SEED + 1)
    recs = []
    for n in list(sizes) + [len(y_full)]:
        for s in seeds:
            sub = rng.choice(len(y_full), size=n, replace=False) if n < len(y_full) else np.arange(n)
            y = y_full[sub]
            for method in METHODS:
                sp = three_way_split(y, seed=int(s), stratify=(method == "stratified"))
                dev = _deviations(y, sp)
                recs.append({"n": n, "seed": int(s), "method": method,
                             "max_abs_dev_pp": max(abs(v) for v in dev.values()),
                             "test_abs_dev_pp": abs(dev["test"]),
                             "min_pos_in_split": min(int(y[v].sum()) for v in sp.values())})
    return pd.DataFrame(recs)


def summarise_sample_size(raw: pd.DataFrame) -> pd.DataFrame:
    out = (raw.groupby(["n", "method"])
           .agg(mean_max=("max_abs_dev_pp", "mean"),
                p95_max=("max_abs_dev_pp", lambda s: s.quantile(0.95)),
                worst=("max_abs_dev_pp", "max"),
                min_pos=("min_pos_in_split", "min"))
           .reset_index())
    out = out.sort_values(["n", "method"], ascending=[True, False])
    return out.rename(columns={"n": "Dataset size n", "method": "Method",
                               "mean_max": "Mean max-|dev| (pp)", "p95_max": "95th pct (pp)",
                               "worst": "Worst seed (pp)", "min_pos": "Fewest >50K in any split"})


def overlap_table(X: pd.DataFrame, splits: dict[str, np.ndarray]) -> pd.DataFrame:
    keys = X[ALL_FEATURES].astype(object).fillna("<NA>").astype(str).agg("|".join, axis=1)
    train_keys = set(keys.iloc[splits["train"]])
    rows = []
    for name in ("val", "test"):
        k = keys.iloc[splits[name]]
        shared = int(k.isin(train_keys).sum())
        rows.append({"Split": name, "n": len(k), "Rows whose exact feature vector also occurs in train": shared,
                     "Share (%)": round(100 * shared / len(k), 3)})
    return pd.DataFrame(rows)


def plot_study(raw: pd.DataFrame, size_raw: pd.DataFrame):
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Left: distribution of |deviation| per split, stratified vs random, over N_SEEDS seeds
    pos = np.arange(len(SPLIT_NAMES))
    width = 0.34
    for j, (method, color) in enumerate(zip(METHODS, SERIES)):
        data = [raw.query("method == @method and split == @s")["deviation_pp"].abs().to_numpy()
                for s in SPLIT_NAMES]
        bp = ax1.boxplot(data, positions=pos + (j - 0.5) * width, widths=width * 0.85,
                         patch_artist=True, showfliers=True, whis=(5, 95),
                         flierprops=dict(marker="o", markersize=2.5, markerfacecolor=color,
                                         markeredgecolor="none", alpha=0.5),
                         medianprops=dict(color="white", linewidth=1.5),
                         whiskerprops=dict(color=color), capprops=dict(color=color))
        for b in bp["boxes"]:
            b.set(facecolor=color, edgecolor=color)
        ax1.plot([], [], color=color, linewidth=6, label=method)
    ax1.set_xticks(pos, SPLIT_NAMES)
    ax1.set_ylabel("|class-proportion deviation| (pp)")
    ax1.set_title(f"Fixed 60/20/20 on full data, {raw['seed'].nunique()} seeds")
    strat_max = raw.query("method == 'stratified'")["deviation_pp"].abs().max()
    ax1.text(0.98, 0.97, f"stratified: max |dev| = {strat_max:.3f} pp\n(boxes collapse onto 0)",
             transform=ax1.transAxes, ha="right", va="top", color=TEXT_SECONDARY, fontsize=8)
    ax1.legend(loc="upper left")
    ax1.grid(axis="x", visible=False)

    # Right: mean and 95th percentile of max-|deviation| vs dataset size
    for method, color in zip(METHODS, SERIES):
        g = size_raw.query("method == @method").groupby("n")["max_abs_dev_pp"]
        mean, p95 = g.mean(), g.quantile(0.95)
        ax2.plot(mean.index, mean.values, color=color, marker="o", markersize=5, label=f"{method} (mean)")
        ax2.plot(p95.index, p95.values, color=color, linestyle="--", linewidth=1.5,
                 label=f"{method} (95th pct)")
    ax2.set_xscale("log")
    ax2.set_xlabel("dataset size n (random sub-samples of Adult, log scale)")
    ax2.set_ylabel("max |deviation| over train/val/test (pp)")
    ax2.set_title(f"Deviation vs. dataset size, {size_raw['seed'].nunique()} seeds per n")
    ax2.legend(loc="upper right")
    fig.suptitle("Q1b – Stratified vs. ordinary random sampling", color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q1b_stratified_vs_random")


def run() -> dict:
    t0 = time.perf_counter()
    X, y_s, _ = load_adult()
    y = y_s.to_numpy()
    splits = create_and_save_splits()

    sizes = split_size_table(y, splits)
    save_table(sizes, "q1b_split_sizes",
               "Q1b fixed stratified 60/20/20 split (seed 42): exact sizes and class counts.",
               col_format="lrrrrrr")

    s42 = seed42_table(y)
    save_table(s42, "q1b_seed42_deviation",
               "Q1b stratified vs. ordinary random 60/20/20 split at seed 42 (pp = percentage points).",
               col_format="llrrrrr")

    seeds = _seed_list(N_SEEDS)
    raw = multiseed_study(y, seeds)
    raw.to_csv(TABLES_DIR / "q1b_multiseed_raw.csv", index=False)
    ms = summarise_multiseed(raw)
    save_table(ms, "q1b_multiseed_deviation",
               f"Q1b absolute class-proportion deviation from the full-data >50K rate over {N_SEEDS} seeds "
               "(pp = percentage points).", col_format="ll" + "r" * 7, float_fmt="{:.3f}")

    size_raw = sample_size_study(y, SAMPLE_SIZES, N_SEEDS_SIZE)
    size_raw.to_csv(TABLES_DIR / "q1b_sample_size_raw.csv", index=False)
    ss = summarise_sample_size(size_raw)
    save_table(ss, "q1b_sample_size_deviation",
               f"Q1b maximum absolute deviation over the three splits vs. dataset size "
               f"({N_SEEDS_SIZE} seeds per size; random sub-samples of Adult).",
               col_format="rlrrrr", float_fmt="{:.3f}")

    ov = overlap_table(X, splits)
    save_table(ov, "q1b_split_overlap",
               "Q1b duplicate feature vectors shared between the training split and the validation/test splits.",
               col_format="lrrr", float_fmt="{:.3f}")

    plot_study(raw, size_raw)
    return {"sizes": sizes, "seed42": s42, "multiseed": ms, "sample_size": ss, "overlap": ov,
            "seconds": time.perf_counter() - t0}


if __name__ == "__main__":
    out = run()
    for k, v in out.items():
        print(f"\n== {k} ==\n{v}")
