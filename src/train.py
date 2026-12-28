"""Leak-free model benchmarking, cost-sensitive threshold tuning, and artifact export.

Run from the project root via ``python src/train.py`` or ``python -m src.train``.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

# Guarantee project root is importable when invoked as `python src/train.py` so
# joblib pickles `src.features.CreditFeatureEngineer` (not `features.CreditFeatureEngineer`).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import RANDOM_STATE, TEST_SIZE, load_and_clean_data, split_data
from src.features import (
    LOAN_GRADE_ORDER,
    NOMINAL_COLS,
    NUMERIC_COLS,
    ORDINAL_COLS,
    CreditFeatureEngineer,
)

MODELS_DIR = PROJECT_ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "pipeline.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"
SAMPLE_BATCH_PATH = PROJECT_ROOT / "data" / "sample_batch.csv"

CV_FOLDS = 5
XGB_INNER_FOLDS = 3
XGB_SEARCH_ITERATIONS = 10
FN_COST = 5
FP_COST = 1
DEFAULT_THRESHOLD = 0.50
SAMPLE_BATCH_SIZE = 30

XGB_PARAM_DISTRIBUTIONS: dict[str, list[int | float]] = {
    "classifier__n_estimators": [150, 250, 350, 450],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__learning_rate": [0.03, 0.05, 0.08, 0.12],
    "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
    "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "classifier__min_child_weight": [1, 3, 5, 7],
}


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Build fold-safe numeric, ordinal, and nominal preprocessing transforms."""
    numeric_steps: list[tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    # Tree ensembles are invariant to monotonic scaling; only linear models need scaling.
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    ordinal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[LOAN_GRADE_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    nominal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(steps=numeric_steps), NUMERIC_COLS),
            ("ordinal", ordinal_pipe, ORDINAL_COLS),
            ("nominal", nominal_pipe, NOMINAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(
    estimator: BaseEstimator, scale_numeric: bool = False
) -> Pipeline:
    """Assemble feature engineering, preprocessing, and classifier in one Pipeline."""
    return Pipeline(
        steps=[
            ("features", CreditFeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
            ("classifier", estimator),
        ]
    )


def compute_scale_pos_weight(y: pd.Series) -> float:
    """Compute the negative-to-positive class ratio strictly from training labels."""
    neg = int((y == 0).sum())
    pos = int((y == 1).sum())
    if pos == 0:
        raise ValueError("Cannot compute scale_pos_weight with zero positive samples.")
    return float(neg / pos)


def evaluate_at_threshold(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    threshold: float,
    fn_cost: int = FN_COST,
    fp_cost: int = FP_COST,
) -> dict[str, Any]:
    """Compute classification metrics, confusion matrix counts, and banking cost."""
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    total_cost = int(fn_cost * fn + fp_cost * fp)

    return {
        "threshold": round(float(threshold), 2),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "total_cost": total_cost,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def _json_safe_params(params: dict[str, Any]) -> dict[str, int | float | str | bool | None]:
    """Convert numpy scalar parameter values to plain JSON-serializable Python types."""
    cleaned: dict[str, int | float | str | bool | None] = {}
    for key, value in params.items():
        if isinstance(value, (np.integer,)):
            cleaned[key] = int(value)
        elif isinstance(value, (np.floating,)):
            cleaned[key] = float(value)
        elif isinstance(value, (np.bool_,)):
            cleaned[key] = bool(value)
        else:
            cleaned[key] = value
    return cleaned


def run_nested_xgb_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    outer_cv: StratifiedKFold,
) -> tuple[list[float], dict[str, Any], float]:
    """Evaluate tuned XGBoost with unbiased nested 5x3 CV, then tune once on X_train.

    Computing ``scale_pos_weight`` and inner hyperparameter search strictly inside
    each outer training fold prevents optimistic CV bias against untuned baselines.
    """
    outer_scores: list[float] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(outer_cv.split(X_train, y_train), start=1):
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

        fold_spw = compute_scale_pos_weight(y_tr)
        fold_pipe = build_pipeline(
            XGBClassifier(
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                scale_pos_weight=fold_spw,
            ),
            scale_numeric=False,
        )
        inner_cv = StratifiedKFold(
            n_splits=XGB_INNER_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE + fold_idx,
        )
        # Keep RandomizedSearchCV single-threaded because XGBClassifier already uses n_jobs=-1.
        search = RandomizedSearchCV(
            estimator=fold_pipe,
            param_distributions=XGB_PARAM_DISTRIBUTIONS,
            n_iter=XGB_SEARCH_ITERATIONS,
            scoring="roc_auc",
            cv=inner_cv,
            random_state=RANDOM_STATE + fold_idx,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_tr, y_tr)
        val_proba = search.predict_proba(X_val)[:, 1]
        outer_scores.append(float(roc_auc_score(y_val, val_proba)))

    # Final single 3-fold search on full X_train to fix hyperparameters for
    # holdout evaluation, OOF threshold tuning, and final pipeline persistence.
    final_spw = compute_scale_pos_weight(y_train)
    base_pipe = build_pipeline(
        XGBClassifier(
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            scale_pos_weight=final_spw,
        ),
        scale_numeric=False,
    )
    final_inner_cv = StratifiedKFold(
        n_splits=XGB_INNER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    final_search = RandomizedSearchCV(
        estimator=base_pipe,
        param_distributions=XGB_PARAM_DISTRIBUTIONS,
        n_iter=XGB_SEARCH_ITERATIONS,
        scoring="roc_auc",
        cv=final_inner_cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True,
    )
    final_search.fit(X_train, y_train)
    return outer_scores, _json_safe_params(final_search.best_params_), final_spw


def sweep_thresholds(
    y_true: np.ndarray | pd.Series,
    oof_proba: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sweep probability thresholds on OOF training probabilities to minimize banking cost."""
    thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)
    sweep_results = [
        evaluate_at_threshold(y_true, oof_proba, float(thr)) for thr in thresholds
    ]
    # Break cost ties by higher recall (fewer missed defaults), then higher F1.
    best_entry = min(
        sweep_results,
        key=lambda row: (row["total_cost"], -row["recall"], -row["f1"]),
    )
    return sweep_results, best_entry


def build_curve_points(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
) -> dict[str, dict[str, list[float]]]:
    """Compute ROC and Precision-Recall curve coordinates on the holdout test set."""
    fpr, tpr, roc_thr = roc_curve(y_true, y_proba, drop_intermediate=True)
    precision, recall, pr_thr = precision_recall_curve(y_true, y_proba)

    return {
        "roc": {
            "fpr": [round(float(v), 5) for v in fpr],
            "tpr": [round(float(v), 5) for v in tpr],
            "thresholds": [
                round(float(v), 5) if np.isfinite(v) else 1.0 for v in roc_thr
            ],
        },
        "pr": {
            "precision": [round(float(v), 5) for v in precision],
            "recall": [round(float(v), 5) for v in recall],
            "thresholds": [round(float(v), 5) for v in pr_thr],
        },
    }


def _print_summary(
    audit_stats: dict[str, Any],
    benchmark_results: list[dict[str, Any]],
    winner_name: str,
    default_eval: dict[str, Any],
    optimal_eval: dict[str, Any],
) -> None:
    """Print audit stats, 4-model benchmark table, and threshold comparison."""
    print("=== DATA CLEANING AUDIT ===")
    print(f"Source file: {audit_stats['source_file']}")
    print(f"Raw rows: {audit_stats['raw_rows']:,}")
    print(f"Null loan_status removed: {audit_stats['null_target_removed']:,}")
    print(f"Exact duplicates removed: {audit_stats['duplicates_removed']:,}")
    print(f"Impossible anomalies removed: {audit_stats['anomalies_removed']:,}")
    print(f"Dropped columns: {', '.join(audit_stats['dropped_columns']) or 'none'}")
    print(
        f"Clean rows: {audit_stats['final_rows']:,} | "
        f"Defaults: {audit_stats['default_count']:,} ({audit_stats['default_rate_pct']:.2f}%)"
    )

    print("\n=== 4-MODEL BENCHMARK (5-FOLD STRATIFIED CV ON X_TRAIN + HOLDOUT X_TEST) ===")
    header = (
        f"{'Model':<28} {'CV ROC-AUC':>16} {'Test ROC-AUC':>13} "
        f"{'Test PR-AUC':>12} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Accuracy':>9}"
    )
    print(header)
    print("-" * len(header))
    for row in benchmark_results:
        cv_str = f"{row['cv_roc_auc_mean']:.4f} +/- {row['cv_roc_auc_std']:.4f}"
        marker = " *" if row["model_name"] == winner_name else ""
        print(
            f"{row['model_name'] + marker:<28} {cv_str:>16} "
            f"{row['test_roc_auc']:>13.4f} {row['test_pr_auc']:>12.4f} "
            f"{row['test_precision']:>10.4f} {row['test_recall']:>8.4f} "
            f"{row['test_f1']:>8.4f} {row['test_accuracy']:>9.4f}"
        )
    print(f"* Winner selected by highest 5-fold CV ROC-AUC: {winner_name}")

    print("\n=== HOLDOUT X_TEST: DEFAULT (0.50) VS. COST-OPTIMIZED THRESHOLD ===")
    thr_header = (
        f"{'Setting':<20} {'Threshold':>10} {'Precision':>10} {'Recall':>8} "
        f"{'F1':>8} {'FN':>6} {'FP':>6} {'Cost (5FN+FP)':>14}"
    )
    print(thr_header)
    print("-" * len(thr_header))
    for label, entry in [("Default", default_eval), ("Cost-Optimized", optimal_eval)]:
        print(
            f"{label:<20} {entry['threshold']:>10.2f} {entry['precision']:>10.4f} "
            f"{entry['recall']:>8.4f} {entry['f1']:>8.4f} "
            f"{entry['fn']:>6} {entry['fp']:>6} {entry['total_cost']:>14,}"
        )


def main() -> None:
    """Execute end-to-end training, evaluation, threshold tuning, and artifact export."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_BATCH_PATH.parent.mkdir(parents=True, exist_ok=True)

    X, y, audit_stats = load_and_clean_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    cv_5 = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    candidate_specs: list[tuple[str, BaseEstimator, bool]] = [
        (
            "Logistic Regression",
            LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
            ),
            True,
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(
                class_weight="balanced", random_state=RANDOM_STATE
            ),
            False,
        ),
    ]

    benchmark_results: list[dict[str, Any]] = []
    candidate_pipelines: dict[str, Pipeline] = {}
    xgb_best_params: dict[str, Any] = {}
    xgb_scale_pos_weight: float | None = None

    for name, estimator, scale_numeric in candidate_specs:
        pipe = build_pipeline(estimator, scale_numeric=scale_numeric)
        cv_out = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv_5,
            scoring="roc_auc",
            n_jobs=1,
        )
        fold_scores = [float(s) for s in cv_out["test_score"]]

        fitted_pipe = clone(pipe)
        fitted_pipe.fit(X_train, y_train)
        test_proba = fitted_pipe.predict_proba(X_test)[:, 1]
        test_eval = evaluate_at_threshold(y_test, test_proba, DEFAULT_THRESHOLD)

        candidate_pipelines[name] = pipe
        benchmark_results.append(
            {
                "model_name": name,
                "cv_strategy": f"{CV_FOLDS}-fold StratifiedKFold",
                "cv_roc_auc_mean": round(float(np.mean(fold_scores)), 6),
                "cv_roc_auc_std": round(float(np.std(fold_scores)), 6),
                "cv_fold_roc_aucs": [round(s, 6) for s in fold_scores],
                "test_roc_auc": round(float(roc_auc_score(y_test, test_proba)), 6),
                "test_pr_auc": round(
                    float(average_precision_score(y_test, test_proba)), 6
                ),
                "test_precision": test_eval["precision"],
                "test_recall": test_eval["recall"],
                "test_f1": test_eval["f1"],
                "test_accuracy": test_eval["accuracy"],
                "best_params": None,
            }
        )

    # Evaluate XGBoost using unbiased nested 5x3 Stratified CV before fixing params.
    xgb_outer_scores, xgb_best_params, xgb_scale_pos_weight = run_nested_xgb_cv(
        X_train, y_train, cv_5
    )
    xgb_fixed_pipe = build_pipeline(
        XGBClassifier(
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            scale_pos_weight=xgb_scale_pos_weight,
        ),
        scale_numeric=False,
    )
    xgb_fixed_pipe.set_params(**xgb_best_params)

    xgb_fitted_pipe = clone(xgb_fixed_pipe)
    xgb_fitted_pipe.fit(X_train, y_train)
    xgb_test_proba = xgb_fitted_pipe.predict_proba(X_test)[:, 1]
    xgb_test_eval = evaluate_at_threshold(y_test, xgb_test_proba, DEFAULT_THRESHOLD)

    candidate_pipelines["XGBoost"] = xgb_fixed_pipe
    benchmark_results.append(
        {
            "model_name": "XGBoost",
            "cv_strategy": (
                f"Nested {CV_FOLDS}x{XGB_INNER_FOLDS} StratifiedKFold "
                f"(RandomizedSearchCV, n_iter={XGB_SEARCH_ITERATIONS})"
            ),
            "cv_roc_auc_mean": round(float(np.mean(xgb_outer_scores)), 6),
            "cv_roc_auc_std": round(float(np.std(xgb_outer_scores)), 6),
            "cv_fold_roc_aucs": [round(s, 6) for s in xgb_outer_scores],
            "test_roc_auc": round(float(roc_auc_score(y_test, xgb_test_proba)), 6),
            "test_pr_auc": round(
                float(average_precision_score(y_test, xgb_test_proba)), 6
            ),
            "test_precision": xgb_test_eval["precision"],
            "test_recall": xgb_test_eval["recall"],
            "test_f1": xgb_test_eval["f1"],
            "test_accuracy": xgb_test_eval["accuracy"],
            "best_params": xgb_best_params,
        }
    )

    winner_row = max(benchmark_results, key=lambda row: row["cv_roc_auc_mean"])
    winner_name = winner_row["model_name"]
    winner_template = candidate_pipelines[winner_name]

    # Generate out-of-fold probabilities on X_train ONLY using the winner's fixed
    # hyperparameters (never re-running nested search inside cross_val_predict).
    oof_proba = cross_val_predict(
        clone(winner_template),
        X_train,
        y_train,
        cv=cv_5,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    threshold_sweep, optimal_oof = sweep_thresholds(y_train, oof_proba)
    optimal_threshold = float(optimal_oof["threshold"])

    # Fit winning pipeline on full X_train and persist single artifact.
    final_pipeline = clone(winner_template)
    final_pipeline.fit(X_train, y_train)
    joblib.dump(final_pipeline, PIPELINE_PATH)

    # Evaluate final winner once on untouched holdout X_test.
    winner_test_proba = final_pipeline.predict_proba(X_test)[:, 1]
    test_eval_default = evaluate_at_threshold(
        y_test, winner_test_proba, DEFAULT_THRESHOLD
    )
    test_eval_optimal = evaluate_at_threshold(
        y_test, winner_test_proba, optimal_threshold
    )
    curve_points = build_curve_points(y_test, winner_test_proba)

    feature_names_out = [
        str(col)
        for col in final_pipeline.named_steps["preprocessor"].get_feature_names_out()
    ]

    metrics_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_stats": audit_stats,
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_default_rate": round(float(y_train.mean()), 6),
            "test_default_rate": round(float(y_test.mean()), 6),
        },
        "cost_assumptions": {
            "fn_cost": FN_COST,
            "fp_cost": FP_COST,
            "formula": f"{FN_COST} * FN + {FP_COST} * FP",
        },
        "winning_model": {
            "name": winner_name,
            "selection_metric": "5-fold CV ROC-AUC (X_train)",
            "cv_roc_auc_mean": winner_row["cv_roc_auc_mean"],
            "cv_roc_auc_std": winner_row["cv_roc_auc_std"],
            "test_roc_auc": round(float(roc_auc_score(y_test, winner_test_proba)), 6),
            "test_pr_auc": round(
                float(average_precision_score(y_test, winner_test_proba)), 6
            ),
            "optimal_threshold": optimal_threshold,
            "best_params": winner_row["best_params"],
            "xgb_scale_pos_weight": round(xgb_scale_pos_weight, 6)
            if xgb_scale_pos_weight is not None
            else None,
            "transformed_feature_names": feature_names_out,
        },
        "benchmark": benchmark_results,
        "threshold_sweep_oof_train": threshold_sweep,
        "optimal_oof_metrics": optimal_oof,
        "holdout_test_evaluation": {
            "default_0_50": test_eval_default,
            "cost_optimized": test_eval_optimal,
        },
        "curves_test": curve_points,
        "artifacts": {
            "pipeline_path": str(PIPELINE_PATH.relative_to(PROJECT_ROOT)),
            "metrics_path": str(METRICS_PATH.relative_to(PROJECT_ROOT)),
            "sample_batch_path": str(SAMPLE_BATCH_PATH.relative_to(PROJECT_ROOT)),
        },
    }

    with METRICS_PATH.open("w", encoding="utf-8") as file_obj:
        json.dump(metrics_payload, file_obj, indent=2)

    sample_batch = X_test.sample(n=SAMPLE_BATCH_SIZE, random_state=RANDOM_STATE)
    with SAMPLE_BATCH_PATH.open("w", encoding="utf-8", newline="") as file_obj:
        sample_batch.to_csv(file_obj, index=False)

    _print_summary(
        audit_stats=audit_stats,
        benchmark_results=benchmark_results,
        winner_name=winner_name,
        default_eval=test_eval_default,
        optimal_eval=test_eval_optimal,
    )
    print(f"\nSaved pipeline: {PIPELINE_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Saved metrics:  {METRICS_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Saved batch:    {SAMPLE_BATCH_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
