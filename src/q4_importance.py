"""Q4e – Feature importance at the level of the 14 original columns.

  * MDI (impurity-based ``feature_importances_``) of the fitted models; the one-hot
    columns of a categorical feature are summed back to that feature.
  * Permutation importance on the validation split (n_repeats=10, scoring=f1_macro,
    random_state=42): the pipeline receives the raw columns, so each original column
    (all of its one-hot columns together) is permuted.
  * Group permutation for correlated groups {education, education-num} and
    {relationship, marital-status, sex}: the columns of a group are permuted jointly
    with one row permutation; the same 10 permutations are used for the individual
    columns, so joint and individual drops are directly comparable.
  * Noise experiment: a random continuous column N(0, 1) (high cardinality) and a random
    binary column (2 values) are appended to the training split; the models are refitted
    with the selected hyperparameters. The validation split receives independent draws of
    the same distributions (needed to compute permutation importance). MDI and
    permutation importance of the noise columns are reported with their ranks.
The test split is not loaded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, SEED, TABLES_DIR
from .plotting import NEUTRAL, SERIES, TEXT_SECONDARY, apply_style, plt, save_figure
from .preprocessing import make_model_pipeline
from .q2_common import load_train_val
from .q4_models import LABELS, N_JOBS, PREP_KWARGS, make_estimator, original_column
from .utils import save_table

MODELS = ["tree", "rf", "ada", "gb"]
NOISE_MODELS = ["tree", "rf", "ada", "gb"]
GROUPS = {"education group": ["education", "education-num"],
          "relationship group": ["relationship", "marital-status", "sex"]}
N_REPEATS = 10
NOISE_COLS = ["noise_continuous", "noise_binary"]


def mdi_by_column(pipe, columns) -> pd.Series:
    names = pipe[0].get_feature_names_out()
    imp = pd.Series(pipe[-1].feature_importances_, index=[original_column(n) for n in names])
    return imp.groupby(level=0).sum().reindex(columns).fillna(0.0)


def _perm(pipe, X, y, name):
    if name == "rf":
        pipe[-1].set_params(n_jobs=N_JOBS)
        r = permutation_importance(pipe, X, y, scoring="f1_macro", n_repeats=N_REPEATS, random_state=SEED, n_jobs=1)
        pipe[-1].set_params(n_jobs=1)
    else:
        r = permutation_importance(pipe, X, y, scoring="f1_macro", n_repeats=N_REPEATS, random_state=SEED,
                                   n_jobs=N_JOBS)
    return pd.DataFrame({"perm_mean": r.importances_mean, "perm_sd": r.importances_std}, index=X.columns)


def run(configs: dict, searches: dict) -> dict:
    Xtr, ytr, Xva, yva = load_train_val()
    cols = list(Xtr.columns)
    long = []
    for name in MODELS:
        pipe = searches[name]["best"]
        mdi = mdi_by_column(pipe, cols)
        perm = _perm(pipe, Xva, yva, name)
        df = perm.assign(mdi=mdi, model=name)
        df["mdi_rank"] = df["mdi"].rank(ascending=False, method="min").astype(int)
        df["perm_rank"] = df["perm_mean"].rank(ascending=False, method="min").astype(int)
        long.append(df.rename_axis("column").reset_index())
        print(f"[Q4e] importance {name}: top MDI {mdi.idxmax()}, top permutation {perm['perm_mean'].idxmax()}")
    long = pd.concat(long, ignore_index=True)
    long.to_csv(TABLES_DIR / "q4e_importance_long.csv", index=False)
    order = long.groupby("column")["perm_rank"].mean().sort_values().index
    wide = pd.DataFrame({"Column": order})
    for name in MODELS:
        g = long[long["model"] == name].set_index("column").loc[order]
        wide[f"{LABELS[name]} MDI"] = g["mdi"].to_numpy()
        wide[f"{LABELS[name]} perm."] = g["perm_mean"].to_numpy()
    save_table(wide, "q4e_importance",
               "Q4e importance per original column: MDI share (one-hot columns summed; training split) and "
               f"permutation importance on the validation split (mean drop in Macro-F1 over {N_REPEATS} repeats). "
               "Rows ordered by mean permutation rank; SDs and ranks in q4e_importance_long.csv.",
               col_format="l" + "r" * 8, float_fmt="{:.4f}")
    plot_importance(long, order)
    groups = group_permutation(searches, Xva, yva)
    noise = noise_experiment(configs)
    return {"importance": long, "groups": groups, "noise": noise}


def group_permutation(searches, Xva, yva) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    perms = [rng.permutation(len(yva)) for _ in range(N_REPEATS)]
    rows = []
    for name in MODELS:
        pipe = searches[name]["best"]
        if name == "rf":
            pipe[-1].set_params(n_jobs=N_JOBS)
        base = f1_score(yva, pipe.predict(Xva), average="macro")

        def drops(columns):
            out = []
            for p in perms:
                Xp = Xva.copy()
                Xp[columns] = Xva[columns].to_numpy()[p]
                out.append(base - f1_score(yva, pipe.predict(Xp), average="macro"))
            return np.array(out)

        for gname, gcols in GROUPS.items():
            joint = drops(gcols)
            ind = {c: drops([c]) for c in gcols}
            s = sum(v.mean() for v in ind.values())
            rows.append({"Model": LABELS[name], "Group": f"{{{', '.join(gcols)}}}",
                         "Joint drop": joint.mean(), "Joint drop SD": joint.std(),
                         "Individual drops": "; ".join(f"{c}: {v.mean():.4f}" for c, v in ind.items()),
                         "Sum of individual drops": s, "Joint − sum": joint.mean() - s,
                         "Max individual drop": max(v.mean() for v in ind.values())})
        if name == "rf":
            pipe[-1].set_params(n_jobs=1)
    df = pd.DataFrame(rows)
    save_table(df, "q4e_group_permutation",
               f"Q4e group permutation on the validation split ({N_REPEATS} row permutations shared by the joint and "
               "the individual permutations; drop in Macro-F1 from the unpermuted validation score).",
               col_format="llrrp{0.27\\linewidth}rrr", float_fmt="{:.4f}")
    return df


def noise_experiment(configs) -> pd.DataFrame:
    Xtr, ytr, Xva, yva = load_train_val()
    rng = np.random.default_rng(SEED)
    Xtr_n = Xtr.assign(noise_continuous=rng.normal(size=len(Xtr)), noise_binary=rng.integers(0, 2, len(Xtr)))
    Xva_n = Xva.assign(noise_continuous=rng.normal(size=len(Xva)), noise_binary=rng.integers(0, 2, len(Xva)))
    cols = list(Xtr_n.columns)
    rows = []
    for name in NOISE_MODELS:
        est = make_estimator(name, configs[name]["params"])
        pipe = make_model_pipeline("tree", est, numeric_features=NUMERIC_FEATURES + NOISE_COLS,
                                   categorical_features=CATEGORICAL_FEATURES, **PREP_KWARGS).fit(Xtr_n, ytr)
        mdi = mdi_by_column(pipe, cols)
        perm = _perm(pipe, Xva_n, yva, name)
        df = perm.assign(mdi=mdi)
        df["mdi_rank"] = df["mdi"].rank(ascending=False, method="min").astype(int)
        df["perm_rank"] = df["perm_mean"].rank(ascending=False, method="min").astype(int)
        for c in cols:
            rows.append({"model": name, "column": c, **df.loc[c].to_dict(),
                         "real_features_with_lower_mdi": int((df.drop(index=NOISE_COLS)["mdi"] < df.at[c, "mdi"]).sum())})
        print(f"[Q4e] noise {name}: MDI rank continuous={df.at['noise_continuous', 'mdi_rank']}, "
              f"binary={df.at['noise_binary', 'mdi_rank']}")
    long = pd.DataFrame(rows)
    long.to_csv(TABLES_DIR / "q4e_noise_importance_long.csv", index=False)
    tbl = long[long["column"].isin(NOISE_COLS)].copy()
    tbl = pd.DataFrame({"Model": tbl["model"].map(LABELS), "Column": tbl["column"],
                        "Distinct train values": [Xtr_n[c].nunique() for c in tbl["column"]],
                        "MDI share": tbl["mdi"], "MDI rank (of 16)": tbl["mdi_rank"],
                        "Real features with lower MDI (of 14)": tbl["real_features_with_lower_mdi"],
                        "Permutation drop (val)": tbl["perm_mean"], "Permutation SD": tbl["perm_sd"],
                        "Permutation rank (of 16)": tbl["perm_rank"]})
    save_table(tbl, "q4e_noise_mdi",
               "Q4e noise experiment: two random columns appended to the training split (N(0,1) continuous; binary "
               "0/1), models refitted with the selected hyperparameters. MDI on the training fit; permutation importance "
               f"on the validation split with independent draws of the noise columns ({N_REPEATS} repeats).",
               col_format="ll" + "r" * 7, float_fmt="{:.4f}")
    plot_noise(long)
    return long


def plot_importance(long, order):
    apply_style()
    fig, axes = plt.subplots(2, len(MODELS), figsize=(15, 8), sharey=True)
    y = np.arange(len(order))[::-1]
    for j, name in enumerate(MODELS):
        g = long[long["model"] == name].set_index("column").loc[order]
        axes[0, j].barh(y, g["mdi"], color=SERIES[0])
        axes[0, j].set_title(f"{LABELS[name]}: MDI share")
        axes[1, j].barh(y, g["perm_mean"], xerr=g["perm_sd"], color=SERIES[1], ecolor=TEXT_SECONDARY, capsize=2)
        axes[1, j].axvline(0, color=NEUTRAL, lw=0.8)
        axes[1, j].set_title(f"{LABELS[name]}: permutation (val)")
        axes[1, j].set_xlabel("drop in Macro-F1")
    for i in range(2):
        axes[i, 0].set_yticks(y, order)
    fig.suptitle("Q4e – MDI (training fit, one-hot summed) vs. permutation importance on the validation split "
                 f"({N_REPEATS} repeats, f1_macro)", color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q4e_importance")


def plot_noise(long):
    apply_style()
    fig, axes = plt.subplots(2, len(NOISE_MODELS), figsize=(19, 8.5))
    for j, name in enumerate(NOISE_MODELS):
        g = long[long["model"] == name].sort_values("mdi")
        colors = [SERIES[1] if c in NOISE_COLS else SERIES[0] for c in g["column"]]
        axes[0, j].barh(g["column"], g["mdi"], color=colors)
        axes[0, j].set_title(f"{LABELS[name]}: MDI share")
        g2 = long[long["model"] == name].set_index("column").loc[g["column"]]
        axes[1, j].barh(g2.index, g2["perm_mean"], xerr=g2["perm_sd"], color=colors, ecolor=TEXT_SECONDARY, capsize=2)
        axes[1, j].axvline(0, color=NEUTRAL, lw=0.8)
        axes[1, j].set_title(f"{LABELS[name]}: permutation (val)")
        axes[1, j].set_xlabel("drop in Macro-F1")
    fig.suptitle("Q4e – Noise experiment (orange: random columns added to the training split; "
                 "same row order as the MDI panel of each model)", color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q4e_noise_mdi")
