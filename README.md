# CENG 463 – Machine Learning Take-Home Midterm

Repository: <https://github.com/kbarisozkan/Take-Home-Midterm>

Status: **set-up and Questions 1–5 done**. The classification test split was loaded once, in Q5e.

## Reproduce

Tested with Python 3.14.7 on Windows 10 (CPU only). From the repository root:

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt

python scripts/run_q1.py --fresh   # downloads Adult, rebuilds split, runs all of Q1 (~3 min on a 4-core laptop CPU)
python scripts/run_q1.py           # same, reusing the saved data snapshot and split
python scripts/run_q2.py           # Q2 (needs the Q1 split + folds); runtime is written to outputs/q2_runtime.txt
python scripts/run_q3.py           # Q3 regression (own data/split); ends with the single Q3 test evaluation
python scripts/run_q3.py --q3c-variants-only   # only the Q3c polynomial diagnostic variants (no test split)
python scripts/run_q4.py           # Q4 trees/ensembles (Q1 split + folds, reads q2_final_configs.json); ~115 min on 4 cores
python scripts/run_q4.py --post-only  # rebuild Q4b tree outputs and the Q4d table/figure from saved results
python scripts/run_q4.py --extend     # targeted grid extension for edge selections (after the full run); ~90 min
python scripts/run_q5.py --no-test    # Q5a–d + validation dry run; no freeze, never loads the test split
python scripts/run_q5.py              # Q5a–d, freeze (JSON + SHA-256), then the ONE test evaluation (~12 min);
                                      # refuses to run again once outputs/models/q5_test_split_loaded.txt exists
python scripts/make_interpretation_tables.py  # supporting tables for the interpretation text (training split + saved results)
python scripts/fix_table_layout.py            # layout-only post-processing of outputs/tables/*.tex (run before compiling)
```

Single parts can also be run as modules, e.g. `python -m src.q1_leakage`.

The report is in `report/main.tex` and reads tables, figures and numbers directly from `outputs/`
and `report/generated/`; the interpretation text is in `report/interpretation.tex` (macros `\Interp…`).
It was compiled with MiKTeX 25.12 (pdfTeX), installed per user with on-the-fly package installation:

```bash
winget install --id MiKTeX.MiKTeX --exact --scope user
initexmf --set-config-value "[MPM]AutoInstall=1"
python scripts/fix_table_layout.py
cd report
pdflatex -interaction=nonstopmode main.tex   # run three times (table of contents and cross-references)
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

The result is `report/main.pdf` (57 pages).

## Conventions

- Global seed **42** (`src/config.py`), used for the split, CV folds, estimators and resampling.
- Data: UCI Adult via OpenML (`fetch_openml("adult", version=2)`), `'?'` → `NaN`,
  target `income_gt_50k = 1` if income `>50K`.
- One fixed stratified **60/20/20** train/validation/test split, stored as row indices in
  `data/splits/` (with the SHA-256 of `data/processed/adult.csv`), shared by Q1, Q2, Q4 and Q5.
  Load it with `src.splits.get_split_data()`.
- All preprocessing is fitted inside scikit-learn `Pipeline`s on training data / training folds only
  (`src/preprocessing.py`). The test split is not used until the final evaluation in Q5e.

## Layout

```
src/
  config.py              seed, paths, feature lists
  data.py                download + clean Adult, processed snapshot
  splits.py              fixed stratified 60/20/20 split (create / load)
  preprocessing.py       ColumnTransformer/Pipeline variants per model family
  environment.py         hardware/software summary -> outputs/environment.txt
  plotting.py, utils.py  figure style, CSV+LaTeX table export, LaTeX macros
  q1_audit.py            Q1a dataset audit
  q1_splits.py           Q1b split sizes, stratified vs random sampling study
  q1_pipeline.py         Q1c preprocessing variants and fit checks
  q1_leakage.py          Q1d controlled leakage demonstration
  q1_protocol_diagram.py Q1e experimental-protocol diagram
  q2_common.py           Q2+ helpers: train/val loader, saved CV folds, metrics, build_candidate(config)
  q2_tuning.py           Q2a/b GridSearchCV per model family (Macro-F1, saved folds)
  q2_validation.py       Q2c validation metrics, curves, OOF threshold analysis
  q2_imbalance.py        Q2d class_weight / uniform prior / training-only oversampling
  q2_errors.py           Q2e misclassified validation examples, subgroup error rates
  q3_data.py             Q3 California Housing snapshot, own 60/20/20 split, KFold assignment
  q3_audit.py            Q3a audit (training split only)
  q3_models.py           Q3b/e/f models, CV tuning, metrics in USD, frozen selection, single test evaluation
  q3_curves.py           Q3c polynomial-degree, tree-depth and RF learning curves
  q3_regularization.py   Q3d Ridge/Lasso alpha, coefficient paths, sparsity, correlated pairs, bootstrap
  q3_residuals.py        Q3e residual plots, largest residuals, grouped residual summaries
  q4_models.py           Q4a/b/e/f grids, GridSearchCV, validation, OOF thresholds, configs, tree analysis
  q4_ensembles.py        Q4c random-forest curves and tree correlation; Q4d boosting staged curves
  q4_importance.py       Q4e MDI vs. permutation importance, group permutation, noise experiment
  q4_extension.py        Q4 targeted grid extension (staged CV for boosting), boundary table over grid ∪ extension
  q5_candidates.py       Q5 candidate set, fitting/timing, saved OOF/validation probabilities, Q5a fold-wise CV
  q5_robustness.py       Q5b MCAR missing values and Gaussian noise on validation copies
  q5_bootstrap.py        Q5c paired bootstrap of ΔMacro-F1; bootstrap CI of a single Macro-F1
  q5_selection.py        Q5d multi-criteria score + weight sensitivity; Q5e freeze and single test evaluation
scripts/run_q1.py        runs set-up + all of Q1
scripts/run_q2.py        runs all of Q2
scripts/run_q3.py        runs all of Q3
scripts/run_q4.py        runs all of Q4 (--extend: targeted grid extension)
scripts/run_q5.py        runs all of Q5 (--no-test: without freezing / test)
scripts/make_interpretation_tables.py  q2e_training_level_counts, q5d_posthoc_noise_robustness
scripts/fix_table_layout.py            layout-only fixes of the generated .tex tables
data/processed/          adult.csv snapshot + metadata (row order fixes split indices)
data/splits/             train/val/test indices, split metadata, 5-fold CV assignment (Q1/Q2/Q4/Q5)
data/splits/q3/          Q3 train/val/test indices, split metadata, 5-fold KFold assignment
outputs/tables/          all tables (.csv + .tex)
outputs/figures/         all figures (.png + .pdf)
outputs/models/          q2_final_configs.json (finalized Q2 hyperparameters, read by Q4/Q5);
                         q3_frozen_selection.json (written before the Q3 test split is loaded), q3_test_results.json;
                         q4_final_configs.json; q5_frozen_selection.json + .sha256 (written before the
                         classification test split is loaded), q5_test_split_loaded.txt, q5_test_results.json
outputs/predictions/     validation and out-of-fold probabilities of the Q2/Q4 candidates; q5_test_proba.csv
outputs/environment.txt  environment summary
report/                  LaTeX report (main.tex, interpretation.tex, generated/q1..q5_numbers.tex, main.pdf)
LLM_USAGE_RECORD.md      log of generative-AI contributions
```

## Outputs of Question 1

| Part | Tables (`outputs/tables/`) | Figures (`outputs/figures/`) |
|---|---|---|
| Q1a | `q1a_audit_overview`, `q1a_audit_columns`, `q1a_audit_anomalies`, `q1a_problematic_predictors` | `q1a_numeric_distributions` |
| Q1b | `q1b_split_sizes`, `q1b_seed42_deviation`, `q1b_multiseed_deviation`, `q1b_sample_size_deviation`, `q1b_split_overlap` (+ raw per-seed CSVs) | `q1b_stratified_vs_random` |
| Q1c | `q1c_pipeline_variants`, `q1c_transform_matrix`, `q1c_nb_discrete_bins`, `q1c_unseen_categories`, `q1c_fit_checks` | – |
| Q1d | `q1d_leakage_results`, `q1d_leakage_details`, `q1d_leakage_per_fold.csv` | `q1d_leakage_auc` |
| Q1e | – | `q1e_protocol_diagram` |

## Outputs of Question 2

| Part | Tables (`outputs/tables/`) | Figures (`outputs/figures/`) |
|---|---|---|
| Q2a/b | `q2_search_spaces`, `q2_cv_summary`, `q2_cv_top_<family>`, `q2_nb_representations`, full `q2_cv_results_<family>.csv` | `q2b_hyperparameter_sensitivity` |
| Q2c | `q2c_validation_metrics`, `q2c_per_class_report`, `q2c_confusion_matrices`, `q2c_threshold_analysis`, `q2c_nb_variants_validation` | `q2c_confusion_matrices`, `q2c_roc_pr_curves`, `q2c_threshold_curves` |
| Q2d | `q2d_imbalance_cv` (+ `_per_fold.csv`), `q2d_imbalance_classwise_validation`, `q2d_resampling_sizes` | `q2d_classwise_errors` |
| Q2e | `q2e_misclassified_examples`, `q2e_misclassified_all.csv`, `q2e_subgroup_errors` | – |

## Outputs of Question 3 (California Housing, metrics in USD)

| Part | Tables (`outputs/tables/`) | Figures (`outputs/figures/`) |
|---|---|---|
| Q3a | `q3a_audit_overview`, `q3a_target_summary`, `q3a_feature_summary`, `q3a_high_corr_pairs`, `q3a_vif`, `q3a_extreme_counts`, `q3a_extreme_rows`, `q3a_correlation_matrix.csv` | `q3a_target_distribution`, `q3a_correlation_heatmap`, `q3a_feature_boxplots` |
| Q3b | `q3b_search_spaces`, `q3b_grid_boundary_check`, full `q3_cv_results_<model>.csv` | – |
| Q3c | `q3c_complexity_curves` (+ `_full.csv`), `q3c_polynomial_variants` (+ `_full.csv`), `q3c_clip_bounds.csv` | `q3c_complexity_curves`, `q3c_polynomial_variants` |
| Q3d | `q3d_alpha_selection`, `q3d_coefficients`, `q3d_lasso_nonzero`, `q3d_pair_coefficients_alpha`, `q3d_pair_bootstrap` (+ raw paths/bootstrap CSVs) | `q3d_alpha_cv_curves`, `q3d_coefficient_paths`, `q3d_correlated_pairs` |
| Q3e | `q3e_metrics`, `q3e_largest_residuals`, `q3e_residuals_by_group`, `q3e_validation_predictions.csv` | `q3e_residual_plots` |
| Q3f | `q3f_test_results` | – |

Finalized Q2 models can be rebuilt (unfitted) with
`src.q2_common.build_candidate(load_configs()["logreg"])`, etc.

## Data source

Becker, B. & Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository,
<https://doi.org/10.24432/C5XW20>; accessed through OpenML (data id 1590, version 2).

## Outputs of Question 4 (trees and ensembles; test split not loaded)

| Part | Tables (`outputs/tables/`) | Figures (`outputs/figures/`) |
|---|---|---|
| Q4a | `q4_search_spaces`, `q4_grid_boundary_check`, full `q4_cv_results_<model>.csv` | – |
| Q4b | `q4b_criterion_comparison`, `q4b_leaf_rules`, `q4b_tree_rules.txt` | `q4b_tree_cv`, `q4b_tree_depth3` |
| Q4c | `q4c_rf_curves`, `q4c_rf_tree_correlation` | `q4c_rf_curves` |
| Q4d | `q4d_staged_summary`, `q4d_staged_curves.csv` | `q4d_boosting_staged` |
| Q4e | `q4e_comparison`, `q4e_importance` (+ `_long.csv`), `q4e_group_permutation`, `q4e_noise_mdi` (+ `q4e_noise_importance_long.csv`) | `q4e_importance`, `q4e_noise_mdi` |
| Q4f | `outputs/models/q4_final_configs.json`, `outputs/predictions/q4_oof_proba.csv`, `q4_val_proba.csv` | – |
| Q4 extension | `q4_grid_extension` (+ `_candidates.csv`), `q4_extension_staged_curves.csv`, `q4_ext_cv_results_rf.csv`; `q4_grid_boundary_check` covers grid ∪ extension | `q4_extension_staged` |

Gradient boosting and AdaBoost were replaced by their extension candidates (higher CV Macro-F1); the random forest kept
its original-grid configuration. Q4d staged curves refer to the original-grid selection.

## Outputs of Question 5 (robustness, uncertainty, selection, single test evaluation)

| Part | Tables (`outputs/tables/`) | Figures (`outputs/figures/`) |
|---|---|---|
| Q5a | `q5a_cv_folds` (+ `q5a_cv_folds_long.csv`) | `q5a_cv_boxplot` |
| Q5b | `q5b_mcar`, `q5b_noise`, `q5b_robustness_summary.csv`, `q5b_robustness_long.csv` | `q5b_robustness` |
| Q5c | `q5c_paired_bootstrap` | `q5c_paired_bootstrap` |
| Q5d | `q5d_criteria` (+ `_full.csv`), `q5d_sensitivity_oat` (+ `_scores.csv`), `q5d_dirichlet` | `q5d_mcda` |
| Q5e | `q5e_test_results`, `q5e_test_per_class`, `q5e_test_confusion`, `q5e_test_bootstrap_ci` (and the same `q5e_val_*` from the validation dry run); `outputs/models/q5_frozen_selection.json`, `.sha256`, `q5_test_split_loaded.txt`, `q5_test_results.json`; `outputs/predictions/q5_test_proba.csv` | `q5e_test_confusion`, `q5e_val_confusion` |


## Supporting tables for the interpretation text

| File (`outputs/tables/`) | Content |
|---|---|
| `q2e_training_level_counts` | training-split row and >50K counts of the rare levels / values quoted in the Q2e error analysis |
| `q5d_posthoc_noise_robustness` | Q5d base-weight scores with the 1σ-noise drop as robustness criterion — post-hoc, after test; frozen selection unchanged |
