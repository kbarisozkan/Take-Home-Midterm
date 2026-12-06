"""Q2a/b – Hyperparameter tuning with GridSearchCV on the fixed 5 folds of the training split.

Selection metric: mean CV Macro-F1 (``refit='f1_macro'``). Every candidate of
every family uses the same folds (PredefinedSplit from train_cv5_folds.csv).
Outputs:
  q2_search_spaces              grids per family (CSV + LaTeX)
  q2_cv_results_<family>.csv    complete cv_results_ (all candidates, all folds)
  q2_cv_top_<family>            top-5 candidates per family (CSV + LaTeX)
  q2_cv_summary                 best candidate per family (CSV + LaTeX)
  q2_nb_representations         best candidate per NB representation (CSV + LaTeX)
  figure q2b_hyperparameter_sensitivity
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from .config import SEED, TABLES_DIR
from .plotting import SERIES, TEXT_SECONDARY, apply_style, plt, save_figure
from .preprocessing import build_preprocessor
from .q2_common import SCORING, SELECTION_METRIC, load_cv, load_train_val
from .utils import save_table

N_JOBS = 4  # 4 parallel workers keep memory below the 7 GB of the test machine

C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
VAR_SMOOTHING_GRID = [1e-11, 1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1, 0.3, 1.0, 3.0]
ALPHA_GRID = [1e-8, 1e-6, 1e-4, 0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0]
N_BINS_GRID = [3, 5, 10, 20, 40, 60, 80, 120]
K_GRID = [5, 15, 25, 51, 75, 101]
WEIGHTS_GRID = ["uniform", "distance"]
P_GRID = [1, 2]

FAMILY_LABELS = {"dummy": "Dummy (most frequent)", "logreg": "Logistic Regression",
                 "naive_bayes": "Naive Bayes", "knn": "k-NN"}


def _searches():
    """Return {family: (pipeline, param_grid, prep_lookup)} where prep_lookup maps the
    id of a preprocessing object in the grid to (prep_family, prep_kwargs, label)."""
    out = {}

    out["dummy"] = (Pipeline([("preprocess", build_preprocessor("linear")),
                              ("model", DummyClassifier(strategy="most_frequent"))]),
                    {"model__strategy": ["most_frequent"]}, {})

    out["logreg"] = (Pipeline([("preprocess", build_preprocessor("linear")),
                               ("model", LogisticRegression(max_iter=5000, random_state=SEED))]),
                     {"model__C": C_GRID, "model__class_weight": [None, "balanced"]}, {})

    lookup = {}
    gauss = build_preprocessor("nb_gaussian")
    lookup[id(gauss)] = ("nb_gaussian", {}, "Gaussian: scaled numerics + one-hot (dense)")
    disc, cat = [], []
    for b in N_BINS_GRID:
        d = build_preprocessor("nb_discrete", n_bins=b)
        lookup[id(d)] = ("nb_discrete", {"n_bins": b}, f"Bernoulli: binned one-hot, {b} bins")
        disc.append(d)
        c = build_preprocessor("nb_categorical", n_bins=b)
        lookup[id(c)] = ("nb_categorical", {"n_bins": b}, f"Categorical: binned codes, {b} bins")
        cat.append(c)
    nb_grid = [
        {"preprocess": [gauss], "model": [GaussianNB()], "model__var_smoothing": VAR_SMOOTHING_GRID},
        {"preprocess": disc, "model": [BernoulliNB()], "model__alpha": ALPHA_GRID},
        {"preprocess": cat, "model": [CategoricalNB()], "model__alpha": ALPHA_GRID},
    ]
    out["naive_bayes"] = (Pipeline([("preprocess", gauss), ("model", GaussianNB())]), nb_grid, lookup)

    out["knn"] = (Pipeline([("preprocess", build_preprocessor("knn")),
                            ("model", KNeighborsClassifier())]),
                  {"model__n_neighbors": K_GRID, "model__weights": WEIGHTS_GRID, "model__p": P_GRID}, {})
    return out


def search_space_table() -> pd.DataFrame:
    rows = [
        ("Dummy", "linear", "strategy", "most_frequent", 1),
        ("Logistic Regression", "linear", "C; class_weight",
         f"C ∈ {C_GRID}; class_weight ∈ {{None, balanced}}", len(C_GRID) * 2),
        ("Naive Bayes – Gaussian", "nb_gaussian", "var_smoothing", f"{VAR_SMOOTHING_GRID}", len(VAR_SMOOTHING_GRID)),
        ("Naive Bayes – Bernoulli", "nb_discrete", "alpha; n_bins (representation)",
         f"alpha ∈ {ALPHA_GRID}; n_bins ∈ {N_BINS_GRID}", len(ALPHA_GRID) * len(N_BINS_GRID)),
        ("Naive Bayes – Categorical", "nb_categorical", "alpha; n_bins (representation)",
         f"alpha ∈ {ALPHA_GRID}; n_bins ∈ {N_BINS_GRID}", len(ALPHA_GRID) * len(N_BINS_GRID)),
        ("k-NN", "knn", "n_neighbors; weights; p",
         f"k ∈ {K_GRID}; weights ∈ {{uniform, distance}}; p ∈ {{1 (Manhattan), 2 (Euclidean)}}",
         len(K_GRID) * len(WEIGHTS_GRID) * len(P_GRID)),
    ]
    df = pd.DataFrame(rows, columns=["Model", "Preprocessing family", "Tuned", "Grid", "Candidates"])
    df["CV fits (5 folds)"] = df["Candidates"] * 5
    return df


def _readable_cv_results(gs: GridSearchCV, lookup: dict) -> pd.DataFrame:
    res = pd.DataFrame(gs.cv_results_)
    labels = []
    for params in gs.cv_results_["params"]:
        if "preprocess" in params:
            labels.append(lookup[id(params["preprocess"])][2])
        else:
            labels.append("")
    res.insert(0, "representation", labels)
    if "param_model" in res:
        res["param_model"] = [type(p["model"]).__name__ for p in gs.cv_results_["params"]]
    if "param_preprocess" in res:
        res = res.drop(columns=["param_preprocess"])
    res["params"] = [
        {k: (v if not hasattr(v, "fit") else type(v).__name__) for k, v in p.items() if k != "preprocess"}
        for p in gs.cv_results_["params"]
    ]
    return res


def _config_from_best(family: str, gs: GridSearchCV, lookup: dict) -> dict:
    bp = gs.best_params_
    best_est = gs.best_estimator_.named_steps["model"]
    if family == "naive_bayes":
        prep_family, prep_kwargs, rep = lookup[id(bp["preprocess"])]
    else:
        prep_family = {"dummy": "linear", "logreg": "linear", "knn": "knn"}[family]
        prep_kwargs, rep = {}, prep_family
    model_params = {k.split("__", 1)[1]: v for k, v in bp.items() if k.startswith("model__")}
    fixed = {"LogisticRegression": {"max_iter": 5000, "random_state": SEED}}.get(type(best_est).__name__, {})
    i = gs.best_index_
    cvr = gs.cv_results_
    return {
        "family": family,
        "display_name": FAMILY_LABELS[family],
        "prep_family": prep_family,
        "prep_kwargs": prep_kwargs,
        "representation": rep,
        "estimator": type(best_est).__name__,
        "params": {**fixed, **model_params},
        "selection": "max mean 5-fold CV Macro-F1 on the training split (GridSearchCV, refit on full training split)",
        "cv": {
            "macro_f1_mean": float(cvr["mean_test_f1_macro"][i]),
            "macro_f1_std": float(cvr["std_test_f1_macro"][i]),
            "macro_f1_folds": [float(cvr[f"split{k}_test_f1_macro"][i]) for k in range(5)],
            "accuracy_mean": float(cvr["mean_test_accuracy"][i]),
            "balanced_accuracy_mean": float(cvr["mean_test_balanced_accuracy"][i]),
            "roc_auc_mean": float(cvr["mean_test_roc_auc"][i]),
            "pr_auc_mean": float(cvr["mean_test_average_precision"][i]),
            "mean_fit_time_s": float(cvr["mean_fit_time"][i]),
            "n_candidates": int(len(cvr["params"])),
        },
    }


def grid_boundary_table(configs: dict) -> pd.DataFrame:
    """For every tuned numeric hyperparameter: selected value vs. the min/max of its grid."""
    rows = []

    def add(model, name, value, grid):
        lo, hi = min(grid), max(grid)
        pos = "lower edge" if value == lo else ("upper edge" if value == hi else "no (interior)")
        rows.append({"Model": model, "Hyperparameter": name, "Selected": f"{value:g}",
                     "Grid min": f"{lo:g}", "Grid max": f"{hi:g}", "At grid boundary": pos})

    lr = configs["logreg"]
    add(lr["display_name"], "C", lr["params"]["C"], C_GRID)
    nb = configs["naive_bayes"]
    if nb["estimator"] == "GaussianNB":
        add(nb["display_name"], "var_smoothing", nb["params"]["var_smoothing"], VAR_SMOOTHING_GRID)
    else:
        add(nb["display_name"], f"alpha ({nb['estimator']})", nb["params"]["alpha"], ALPHA_GRID)
        add(nb["display_name"], "n_bins", nb["prep_kwargs"]["n_bins"], N_BINS_GRID)
    kn = configs["knn"]
    add(kn["display_name"], "n_neighbors", kn["params"]["n_neighbors"], K_GRID)
    return pd.DataFrame(rows)


def _pm(mean, std):
    return f"{mean:.4f} ± {std:.4f}"


def run() -> dict:
    Xtr, ytr, _, _ = load_train_val()
    cv = load_cv(Xtr.index)
    save_table(search_space_table(), "q2_search_spaces",
               "Q2b hyperparameter search spaces (GridSearchCV, identical 5 folds of the training split, "
               "selection metric: mean CV Macro-F1).",
               col_format="lll p{0.42\\linewidth}rr")

    configs, results, timings = {}, {}, {}
    nb_lookup = {}
    for family, (pipe, grid, lookup) in _searches().items():
        t0 = time.perf_counter()
        gs = GridSearchCV(pipe, grid, scoring=SCORING, refit=SELECTION_METRIC, cv=cv,
                          n_jobs=N_JOBS, error_score="raise", return_train_score=False)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Bins whose width are too small")
            gs.fit(Xtr, ytr)
        timings[family] = time.perf_counter() - t0
        res = _readable_cv_results(gs, lookup)
        res.to_csv(TABLES_DIR / f"q2_cv_results_{family}.csv", index=False, encoding="utf-8-sig")
        results[family] = res
        configs[family] = _config_from_best(family, gs, lookup)
        configs[family]["cv"]["search_time_s"] = timings[family]
        if family == "naive_bayes":
            nb_lookup = lookup
        print(f"[Q2b] {family}: {len(res)} candidates, best CV Macro-F1 = "
              f"{configs[family]['cv']['macro_f1_mean']:.4f} ({timings[family]:.1f}s)")

        top = res.sort_values("rank_test_f1_macro").head(5)
        top_tbl = pd.DataFrame({
            "Rank": top["rank_test_f1_macro"].to_numpy(),
            "Representation": top["representation"].replace("", "--").to_numpy(),
            "Parameters": [", ".join(f"{k.replace('model__', '')}={v}" for k, v in p.items()) for p in top["params"]],
            "Macro-F1": [_pm(m, s) for m, s in zip(top["mean_test_f1_macro"], top["std_test_f1_macro"])],
            "Accuracy": [_pm(m, s) for m, s in zip(top["mean_test_accuracy"], top["std_test_accuracy"])],
            "ROC-AUC": [_pm(m, s) for m, s in zip(top["mean_test_roc_auc"], top["std_test_roc_auc"])],
        })
        save_table(top_tbl, f"q2_cv_top_{family}",
                   f"Q2b top-5 candidates for {FAMILY_LABELS[family]} (5-fold CV on the training split, mean ± SD).",
                   col_format="rp{0.2\\linewidth}p{0.28\\linewidth}lll")

    # ---- summary of the finalized candidate per family ----
    summary = pd.DataFrame([{
        "Model": c["display_name"],
        "Representation": c["representation"],
        "Selected hyperparameters": ", ".join(f"{k}={v}" for k, v in c["params"].items()
                                              if k not in ("max_iter", "random_state")),
        "CV Macro-F1": _pm(c["cv"]["macro_f1_mean"], c["cv"]["macro_f1_std"]),
        "CV Accuracy": f"{c['cv']['accuracy_mean']:.4f}",
        "CV ROC-AUC": f"{c['cv']['roc_auc_mean']:.4f}",
        "CV PR-AUC": f"{c['cv']['pr_auc_mean']:.4f}",
        "Candidates": c["cv"]["n_candidates"],
        "Search time (s)": round(c["cv"]["search_time_s"], 1),
    } for c in configs.values()])
    save_table(summary, "q2_cv_summary",
               "Q2b finalized candidate per model family: best mean 5-fold CV Macro-F1 on the training split.",
               col_format="lp{0.17\\linewidth}p{0.2\\linewidth}lllllr")

    # ---- NB representation comparison (best per representation) ----
    nb = results["naive_bayes"]
    idx = nb.groupby("representation")["mean_test_f1_macro"].idxmax()
    rep = nb.loc[idx].sort_values("mean_test_f1_macro", ascending=False)
    nb_rep = pd.DataFrame({
        "Representation": rep["representation"].to_numpy(),
        "Model": rep["param_model"].to_numpy(),
        "Best smoothing": [", ".join(f"{k.replace('model__', '')}={v}" for k, v in p.items() if k != "model")
                           for p in rep["params"]],
        "CV Macro-F1": [_pm(m, s) for m, s in zip(rep["mean_test_f1_macro"], rep["std_test_f1_macro"])],
        "CV ROC-AUC": [_pm(m, s) for m, s in zip(rep["mean_test_roc_auc"], rep["std_test_roc_auc"])],
        "CV PR-AUC": [_pm(m, s) for m, s in zip(rep["mean_test_average_precision"], rep["std_test_average_precision"])],
    })
    save_table(nb_rep, "q2_nb_representations",
               "Q2b Naive Bayes: best candidate for each representation (5-fold CV on the training split).",
               col_format="p{0.27\\linewidth}llll l")
    # build configs for each NB representation's best candidate (used for the validation comparison)
    nb_variant_configs = {}
    for _, row in rep.iterrows():
        pf, pk, label = next(v for v in nb_lookup.values() if v[2] == row["representation"])
        params = {k.replace("model__", ""): v for k, v in row["params"].items() if k != "model"}
        nb_variant_configs[label] = {"prep_family": pf, "prep_kwargs": pk, "estimator": row["param_model"],
                                     "params": params, "cv_macro_f1_mean": float(row["mean_test_f1_macro"]),
                                     "cv_macro_f1_std": float(row["std_test_f1_macro"])}

    boundary = grid_boundary_table(configs)
    save_table(boundary, "q2_grid_boundary_check",
               "Q2b grid-boundary check: position of each selected numeric hyperparameter within its final grid "
               "(lower/upper = the optimum lies on the edge of the searched range).",
               col_format="llllll")
    for c in configs.values():
        c["grid_boundary"] = boundary[boundary["Model"] == c["display_name"]][
            ["Hyperparameter", "Selected", "At grid boundary"]].to_dict("records")

    plot_sensitivity(results)
    return {"configs": configs, "boundary": boundary, "results": results, "summary": summary, "nb_representations": nb_rep,
            "nb_variant_configs": nb_variant_configs, "timings": timings}


def plot_sensitivity(results: dict):
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.4))

    # Logistic regression: Macro-F1 vs C
    ax = axes[0]
    lr = results["logreg"]
    for (cw, label), color in zip(((None, "class_weight=None"), ("balanced", "class_weight=balanced")), SERIES):
        # read the parameters from the params dicts: cv_results_ stores None as a masked value
        cw_vals = [p["model__class_weight"] for p in lr["params"]]
        c_vals = np.array([p["model__C"] for p in lr["params"]], dtype=float)
        mask = np.array([v == cw for v in cw_vals])
        order_c = np.argsort(c_vals[mask])
        ax.errorbar(c_vals[mask][order_c] * (1.08 if cw == "balanced" else 1.0),
                    lr["mean_test_f1_macro"].to_numpy()[mask][order_c],
                    yerr=lr["std_test_f1_macro"].to_numpy()[mask][order_c],
                    color=color, marker="o", markersize=4, capsize=2, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("C (inverse regularisation strength)")
    ax.set_ylabel("CV Macro-F1 (mean ± SD)")
    ax.set_title("Logistic Regression")
    ax.legend(loc="lower right")

    # Naive Bayes: best per representation
    ax = axes[1]
    nb = results["naive_bayes"]
    best = nb.loc[nb.groupby("representation")["mean_test_f1_macro"].idxmax()]
    order = ["Gaussian: scaled numerics + one-hot (dense)"] + \
            [f"Bernoulli: binned one-hot, {b} bins" for b in N_BINS_GRID] + \
            [f"Categorical: binned codes, {b} bins" for b in N_BINS_GRID]
    best = best.set_index("representation").loc[order]
    ypos = np.arange(len(order))[::-1]
    ax.barh(ypos, best["mean_test_f1_macro"], xerr=best["std_test_f1_macro"], color=SERIES[0],
            height=0.6, capsize=2, error_kw={"elinewidth": 1})
    short = ["Gaussian (scaled)"] + [f"Bernoulli, {b} bins" for b in N_BINS_GRID] + \
            [f"Categorical, {b} bins" for b in N_BINS_GRID]
    ax.set_yticks(ypos, short)
    lo = best["mean_test_f1_macro"].min() - 0.05
    ax.set_xlim(max(0, lo), best["mean_test_f1_macro"].max() + 0.04)
    for yp, v, s in zip(ypos, best["mean_test_f1_macro"], best["std_test_f1_macro"]):
        ax.text(v + s + 0.003, yp, f"{v:.3f}", va="center", fontsize=7.5, color=TEXT_SECONDARY)
    ax.set_xlabel("best CV Macro-F1 per representation")
    ax.set_title("Naive Bayes")
    ax.grid(axis="y", visible=False)

    # kNN: Macro-F1 vs k
    ax = axes[2]
    kn = results["knn"]
    combos = [("uniform", 1), ("uniform", 2), ("distance", 1), ("distance", 2)]
    for j, ((w, p), color) in enumerate(zip(combos, SERIES)):
        sub = kn[(kn["param_model__weights"] == w) & (kn["param_model__p"].astype(int) == p)]
        sub = sub.sort_values("param_model__n_neighbors")
        ax.errorbar(sub["param_model__n_neighbors"].astype(int) + (j - 1.5) * 0.8, sub["mean_test_f1_macro"],
                    yerr=sub["std_test_f1_macro"], color=color, marker="o", markersize=4, capsize=2,
                    label=f"{w}, p={p}")
    ax.set_xlabel("n_neighbors (k)")
    ax.set_ylabel("CV Macro-F1 (mean ± SD)")
    ax.set_title("k-NN")
    ax.legend(loc="lower right")
    fig.suptitle("Q2b – Hyperparameter sensitivity (5-fold CV on the training split, identical folds)",
                 color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q2b_hyperparameter_sensitivity")
