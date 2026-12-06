"""Q3b/d/e/f – Regression models, CV tuning, validation metrics, frozen selection and final test.

Every model is a Pipeline; linear models standardise the features inside the
pipeline (refitted in each training fold). All CV uses the saved 5-fold KFold
of the Q3 training split (data/splits/q3/train_kfold5.csv, seed 42).
Hyperparameters are chosen by mean CV RMSE; the family is chosen by validation
RMSE (rule frozen in outputs/models/q3_frozen_selection.json BEFORE the test
split is loaded). Metrics are reported in USD (target × 100,000), R² unitless.
"""
from __future__ import annotations

import datetime as _dt
import json
import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .config import OUTPUTS_DIR, SEED, TABLES_DIR
from .q3_data import USD_PER_UNIT, load_cv, load_q3
from .utils import save_table

MODELS_DIR = OUTPUTS_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FROZEN_PATH = MODELS_DIR / "q3_frozen_selection.json"
TEST_PATH = MODELS_DIR / "q3_test_results.json"
N_JOBS = 4

RIDGE_ALPHAS = np.logspace(-4, 4, 33)
LASSO_ALPHAS = np.logspace(-6, 1, 29)
TREE_GRID = {"model__max_depth": [3, 4, 5, 6, 8, 10, 12, 15, 20, None],
             "model__min_samples_leaf": [1, 5, 10, 20, 50, 100]}
RF_N_ESTIMATORS = 200
RF_GRID = {"model__max_depth": [10, 20, None], "model__max_features": [0.33, 0.5, 1.0],
           "model__min_samples_leaf": [1, 3, 5]}
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}

LABELS = {"dummy": "Dummy (mean)", "ols": "OLS", "ridge": "Ridge", "lasso": "Lasso",
          "tree": "Decision tree", "rf": "Random forest"}
ORDER = list(LABELS)


def build_model(name: str, params: dict | None = None) -> Pipeline:
    params = params or {}
    if name == "dummy":
        pipe = Pipeline([("model", DummyRegressor(strategy="mean"))])
    elif name == "ols":
        pipe = Pipeline([("scale", StandardScaler()), ("model", LinearRegression())])
    elif name == "ridge":
        pipe = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
    elif name == "lasso":
        pipe = Pipeline([("scale", StandardScaler()), ("model", Lasso(max_iter=200_000, tol=1e-6))])
    elif name == "tree":
        pipe = Pipeline([("model", DecisionTreeRegressor(random_state=SEED))])
    elif name == "rf":
        pipe = Pipeline([("model", RandomForestRegressor(n_estimators=RF_N_ESTIMATORS, random_state=SEED,
                                                         n_jobs=1))])
    else:
        raise ValueError(name)
    return pipe.set_params(**params)


def grids() -> dict:
    return {"dummy": {"model__strategy": ["mean"]},
            "ols": {"model__fit_intercept": [True]},
            "ridge": {"model__alpha": list(RIDGE_ALPHAS)},
            "lasso": {"model__alpha": list(LASSO_ALPHAS)},
            "tree": TREE_GRID,
            "rf": RF_GRID}


def search_space_table() -> pd.DataFrame:
    def rng(a):
        return f"logspace({np.log10(a[0]):g}, {np.log10(a[-1]):g}, {len(a)})"
    rows = [
        ("Dummy (mean)", "–", "strategy = mean", 1),
        ("OLS", "StandardScaler", "– (no hyperparameter)", 1),
        ("Ridge", "StandardScaler", f"alpha ∈ {rng(RIDGE_ALPHAS)}", len(RIDGE_ALPHAS)),
        ("Lasso", "StandardScaler", f"alpha ∈ {rng(LASSO_ALPHAS)}", len(LASSO_ALPHAS)),
        ("Decision tree", "none", f"max_depth ∈ {TREE_GRID['model__max_depth']}; "
                                  f"min_samples_leaf ∈ {TREE_GRID['model__min_samples_leaf']}",
         len(TREE_GRID["model__max_depth"]) * len(TREE_GRID["model__min_samples_leaf"])),
        ("Random forest", "none", f"n_estimators = {RF_N_ESTIMATORS}; max_depth ∈ {RF_GRID['model__max_depth']}; "
                                  f"max_features ∈ {RF_GRID['model__max_features']}; "
                                  f"min_samples_leaf ∈ {RF_GRID['model__min_samples_leaf']}",
         int(np.prod([len(v) for v in RF_GRID.values()]))),
    ]
    df = pd.DataFrame(rows, columns=["Model", "Scaling in pipeline", "Grid", "Candidates"])
    df["CV fits (5 folds)"] = df["Candidates"] * 5
    return df


def metrics_usd(y, pred) -> dict:
    return {"MAE": mean_absolute_error(y, pred) * USD_PER_UNIT,
            "RMSE": root_mean_squared_error(y, pred) * USD_PER_UNIT,
            "R2": r2_score(y, pred)}


def _clean(v):
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def tune_all() -> dict:
    data = load_q3()
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    cv = load_cv()
    save_table(search_space_table(), "q3b_search_spaces",
               "Q3b models and hyperparameter grids (GridSearchCV, saved 5-fold KFold of the Q3 training split, "
               "selection metric: mean CV RMSE).", col_format="llp{0.52\\linewidth}rr")
    results, configs = {}, {}
    for name in ORDER:
        t0 = time.perf_counter()
        gs = GridSearchCV(build_model(name), grids()[name], scoring=SCORING, refit="rmse", cv=cv,
                          n_jobs=N_JOBS, return_train_score=True, error_score="raise")
        gs.fit(Xtr, ytr)
        secs = time.perf_counter() - t0
        res = pd.DataFrame(gs.cv_results_)
        res.drop(columns=[c for c in res.columns if c == "params"]).to_csv(
            TABLES_DIR / f"q3_cv_results_{name}.csv", index=False)
        results[name] = res
        i = gs.best_index_
        best = gs.best_estimator_
        t1 = time.perf_counter()
        pred_va = best.predict(Xva)
        pred_s = time.perf_counter() - t1
        configs[name] = {
            "display_name": LABELS[name],
            "params": {k: _clean(v) for k, v in gs.best_params_.items()},
            "cv": {
                "rmse_mean": -res["mean_test_rmse"][i] * USD_PER_UNIT, "rmse_std": res["std_test_rmse"][i] * USD_PER_UNIT,
                "mae_mean": -res["mean_test_mae"][i] * USD_PER_UNIT, "mae_std": res["std_test_mae"][i] * USD_PER_UNIT,
                "r2_mean": res["mean_test_r2"][i], "r2_std": res["std_test_r2"][i],
                "train_rmse_mean": -res["mean_train_rmse"][i] * USD_PER_UNIT,
                "n_candidates": int(len(res)), "search_time_s": secs,
            },
            "train_in_sample": metrics_usd(ytr, best.predict(Xtr)),
            "validation": metrics_usd(yva, pred_va),
            "predict_val_s": pred_s,
        }
        configs[name]["cv"] = {k: _clean(v) for k, v in configs[name]["cv"].items()}
        print(f"[Q3b] {name}: CV RMSE {configs[name]['cv']['rmse_mean']:,.0f} USD, "
              f"val RMSE {configs[name]['validation']['RMSE']:,.0f} USD ({secs:.1f}s)")
    metrics_table(configs)
    grid_boundary_table(configs)
    return {"configs": configs, "results": results}


def grid_boundary_table(configs: dict) -> pd.DataFrame:
    """Position of every CV-selected hyperparameter in its grid (None = unlimited depth, ordered last)."""
    rows = []
    for name in ("ridge", "lasso", "tree", "rf"):
        for key, grid in grids()[name].items():
            sel = configs[name]["params"][key]
            order = sorted([g for g in grid if g is not None]) + ([None] if None in grid else [])
            pos = order.index(sel) if sel in order else [i for i, g in enumerate(order)
                                                         if g is not None and np.isclose(g, sel)][0]
            edge = "lower edge" if pos == 0 else ("upper edge" if pos == len(order) - 1 else "no (interior)")
            f = lambda v: "None (unlimited)" if v is None else _fmt(float(v) if isinstance(v, (float, np.floating)) else v)
            rows.append({"Model": LABELS[name], "Hyperparameter": key.replace("model__", ""), "Selected": f(sel),
                         "Grid min": f(order[0]), "Grid max": f(order[-1]), "At grid boundary": edge})
    df = pd.DataFrame(rows)
    save_table(df, "q3b_grid_boundary_check",
               "Q3b position of each CV-selected hyperparameter in its grid (max_depth=None = unlimited, "
               "treated as the largest value).", col_format="llllll")
    return df


def metrics_table(configs: dict) -> pd.DataFrame:
    rows = []
    for name in ORDER:
        c = configs[name]
        rows.append({
            "Model": c["display_name"],
            "Selected hyperparameters": ", ".join(f"{k.replace('model__', '')}={_fmt(v)}" for k, v in c["params"].items()
                                                  if k not in ("model__strategy", "model__fit_intercept")) or "--",
            "CV MAE (USD)": f"{c['cv']['mae_mean']:,.0f} ± {c['cv']['mae_std']:,.0f}",
            "CV RMSE (USD)": f"{c['cv']['rmse_mean']:,.0f} ± {c['cv']['rmse_std']:,.0f}",
            "CV R²": f"{c['cv']['r2_mean']:.4f} ± {c['cv']['r2_std']:.4f}",
            "Val MAE (USD)": f"{c['validation']['MAE']:,.0f}",
            "Val RMSE (USD)": f"{c['validation']['RMSE']:,.0f}",
            "Val R²": f"{c['validation']['R2']:.4f}",
        })
    df = pd.DataFrame(rows)
    save_table(df, "q3e_metrics",
               "Q3e MAE, RMSE (USD) and R²: 5-fold CV on the Q3 training split (mean ± SD; best candidate of each "
               "grid) and validation split (model refitted on the training split).",
               col_format="lp{0.2\\linewidth}llllll")
    return df


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


# ---------------------------------------------------------------------------
# Q3f – freeze, then evaluate once on the test split
# ---------------------------------------------------------------------------
SELECTION_RULE = ("Hyperparameters of each family: lowest mean 5-fold CV RMSE on the Q3 training split. "
                  "Selected model: the finalized family with the lowest validation RMSE (ties: lower CV RMSE). "
                  "All finalized models are refitted on the training split only (no refit on train+validation). "
                  "Decided before the test split is loaded.")


def select(configs: dict) -> str:
    """Frozen selection rule (validation RMSE, ties broken by CV RMSE); never uses test data."""
    cands = [n for n in ORDER if n != "dummy"]
    return min(cands, key=lambda n: (configs[n]["validation"]["RMSE"], configs[n]["cv"]["rmse_mean"]))


def freeze(configs: dict) -> dict:
    selected = select(configs)
    frozen = {
        "frozen_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "selection_rule": SELECTION_RULE,
        "selected_model": selected,
        "models": {n: {"display_name": configs[n]["display_name"], "params": configs[n]["params"],
                       "cv": configs[n]["cv"], "validation": configs[n]["validation"]} for n in ORDER},
        "test_split_loaded_before_freeze": False,
    }
    FROZEN_PATH.write_text(json.dumps(frozen, indent=2, default=_clean), encoding="utf-8")
    return frozen


def evaluate_test_once() -> pd.DataFrame:
    """Load the frozen selection, refit every frozen model on the training split, and
    evaluate it once on the Q3 test split."""
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    data = load_q3(include_test=True)   # the only place where the Q3 test split is loaded
    Xtr, ytr = data["train"]
    Xte, yte = data["test"]
    rows, out = [], {}
    for name, m in frozen["models"].items():
        model = build_model(name, m["params"]).fit(Xtr, ytr)
        met = metrics_usd(yte, model.predict(Xte))
        out[name] = met
        rows.append({"Model": m["display_name"] + (" (selected)" if name == frozen["selected_model"] else ""),
                     "Test MAE (USD)": f"{met['MAE']:,.0f}", "Test RMSE (USD)": f"{met['RMSE']:,.0f}",
                     "Test R²": f"{met['R2']:.4f}",
                     "Val RMSE (USD)": f"{m['validation']['RMSE']:,.0f}", "Val R²": f"{m['validation']['R2']:.4f}"})
    df = pd.DataFrame(rows)
    save_table(df, "q3f_test_results",
               f"Q3f single final evaluation on the Q3 test split (n={len(yte)}) of all frozen models "
               "(refitted on the training split; selection frozen beforehand). Validation values repeated for reference.",
               col_format="lrrrrr")
    TEST_PATH.write_text(json.dumps({"evaluated_at": _dt.datetime.now().isoformat(timespec="seconds"),
                                     "frozen_file": FROZEN_PATH.name, "frozen_at": frozen["frozen_at"],
                                     "n_test": int(len(yte)), "results": out}, indent=2), encoding="utf-8")
    return df
