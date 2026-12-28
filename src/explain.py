"""Inference, 3-tier underwriting routing, SHAP explainability, what-if simulation,
batch scoring, and holdout segment fairness auditing.

Run from the project root via ``.venv/bin/python src/explain.py`` or
``python -m src.explain`` to generate ``models/explain_summary.json``.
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
import shap
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Guarantee project root is importable when invoked as `python src/explain.py`
# so joblib unpickles `src.features.CreditFeatureEngineer` cleanly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import RANDOM_STATE, load_and_clean_data, split_data
from src.features import LOAN_GRADE_ORDER, NOMINAL_COLS, REQUIRED_INPUT_COLS

MODELS_DIR = PROJECT_ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "pipeline.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"
EXPLAIN_SUMMARY_PATH = MODELS_DIR / "explain_summary.json"
SAMPLE_BATCH_PATH = PROJECT_ROOT / "data" / "sample_batch.csv"

DEFAULT_LOW_CUTOFF = 0.30
DEFAULT_HIGH_CUTOFF = 0.50
GLOBAL_SHAP_SAMPLE_SIZE = 1000
MIN_REFERENCE_SEGMENT_SIZE = 100

TIER_AUTO_APPROVE = "Auto-Approve"
TIER_MANUAL_REVIEW = "Manual Review"
TIER_AUTO_REJECT = "Auto-Reject"

AGE_BINS = [17, 25, 35, 50, 200]
AGE_LABELS = ["18-25", "26-35", "36-50", "51+"]


def load_pipeline(path: Path = PIPELINE_PATH) -> Pipeline:
    """Load the persisted end-to-end underwriting Pipeline via joblib."""
    pipeline_path = Path(path)
    if not pipeline_path.exists():
        raise FileNotFoundError(f"Saved pipeline not found: {pipeline_path}")
    return joblib.load(pipeline_path)


def load_metrics(path: Path = METRICS_PATH) -> dict[str, Any]:
    """Load real training and evaluation metrics from ``models/metrics.json``."""
    metrics_path = Path(path)
    if not metrics_path.exists():
        raise FileNotFoundError(f"Saved metrics file not found: {metrics_path}")
    with metrics_path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def get_default_cutoffs(metrics: dict[str, Any] | None = None) -> tuple[float, float]:
    """Read the cost-optimized low cutoff from metrics.json and pair with 0.50."""
    loaded = metrics if metrics is not None else load_metrics()
    low_cutoff = float(
        loaded.get("winning_model", {}).get("optimal_threshold", DEFAULT_LOW_CUTOFF)
    )
    high_cutoff = max(DEFAULT_HIGH_CUTOFF, round(low_cutoff + 0.05, 2))
    return low_cutoff, high_cutoff


def _validate_required_columns(df_raw: pd.DataFrame) -> None:
    """Validate that required raw applicant columns exist before inference."""
    if not isinstance(df_raw, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df_raw).__name__}.")
    missing = [col for col in REQUIRED_INPUT_COLS if col not in df_raw.columns]
    if missing:
        raise ValueError(f"Missing required applicant columns: {missing}")


def _validate_cutoffs(low_cutoff: float, high_cutoff: float) -> None:
    """Ensure underwriting cutoffs form valid ordered probability thresholds."""
    if not (0.0 <= low_cutoff < high_cutoff <= 1.0):
        raise ValueError(
            f"Cutoffs must satisfy 0 <= low_cutoff < high_cutoff <= 1, "
            f"got low_cutoff={low_cutoff}, high_cutoff={high_cutoff}."
        )


def _to_json_scalar(value: Any) -> Any:
    """Convert numpy/pandas scalars to strict JSON-safe Python values (no NaN/Inf)."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return numeric if np.isfinite(numeric) else None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def predict_risk_score(df_raw: pd.DataFrame, pipeline: Pipeline) -> np.ndarray:
    """Return predicted Default Risk Scores (positive-class model output).

    Note: Because the winning XGBoost classifier was trained with
    ``scale_pos_weight`` to counter class imbalance (~21.9% defaults), these
    outputs are default risk ranking scores rather than strictly calibrated
    real-world default probabilities.
    """
    _validate_required_columns(df_raw)
    return np.asarray(pipeline.predict_proba(df_raw)[:, 1], dtype=float)


def route_decision(
    risk_score: float,
    low_cutoff: float = DEFAULT_LOW_CUTOFF,
    high_cutoff: float = DEFAULT_HIGH_CUTOFF,
) -> dict[str, Any]:
    """Route a Default Risk Score into a 3-tier underwriting decision."""
    _validate_cutoffs(low_cutoff, high_cutoff)
    score = float(risk_score)
    if not np.isfinite(score):
        raise ValueError(f"risk_score must be finite, got {risk_score!r}.")

    if score < low_cutoff:
        tier = TIER_AUTO_APPROVE
        risk_band = "Low Risk"
        description = "Below cost-optimized cutoff; eligible for automated approval."
    elif score < high_cutoff:
        tier = TIER_MANUAL_REVIEW
        risk_band = "Borderline Risk"
        description = "Between cutoffs; route to human underwriter for manual review."
    else:
        tier = TIER_AUTO_REJECT
        risk_band = "High Risk"
        description = "At or above high-risk cutoff; recommend automated decline."

    return {
        "risk_score": round(score, 6),
        "decision_tier": tier,
        "risk_band": risk_band,
        "description": description,
        "low_cutoff": round(float(low_cutoff), 4),
        "high_cutoff": round(float(high_cutoff), 4),
    }


def _transform_for_model(
    df_raw: pd.DataFrame, pipeline: Pipeline
) -> tuple[pd.DataFrame, np.ndarray, list[str], Any]:
    """Apply feature engineering and preprocessing steps from the loaded Pipeline."""
    _validate_required_columns(df_raw)
    feature_step = pipeline.named_steps["features"]
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_engineered = feature_step.transform(df_raw)
    X_transformed = np.asarray(preprocessor.transform(X_engineered), dtype=float)
    feature_names = [str(col) for col in preprocessor.get_feature_names_out()]
    return X_engineered, X_transformed, feature_names, classifier


def _compute_raw_shap(
    X_transformed: np.ndarray, classifier: Any
) -> tuple[np.ndarray, float, str]:
    """Compute exact TreeSHAP values in log-odds space with XGBoost booster fallback."""
    try:
        explainer = shap.TreeExplainer(classifier)
        raw_values = explainer.shap_values(X_transformed)
        if isinstance(raw_values, list):
            # Binary classifiers in some SHAP versions return [class_0, class_1].
            shap_matrix = np.asarray(raw_values[-1], dtype=float)
            expected = explainer.expected_value
            base_value = float(expected[-1]) if np.ndim(expected) > 0 else float(expected)
        else:
            shap_array = np.asarray(raw_values, dtype=float)
            if shap_array.ndim == 3:
                shap_matrix = shap_array[:, :, -1]
                expected = explainer.expected_value
                base_value = (
                    float(expected[-1]) if np.ndim(expected) > 0 else float(expected)
                )
            else:
                shap_matrix = shap_array
                expected = explainer.expected_value
                base_value = (
                    float(np.asarray(expected).ravel()[0])
                    if np.ndim(expected) > 0
                    else float(expected)
                )
        if shap_matrix.ndim == 1:
            shap_matrix = shap_matrix.reshape(1, -1)
        return shap_matrix, base_value, "TreeExplainer"
    except Exception:
        # Native XGBoost pred_contribs computes exact TreeSHAP directly in C++,
        # insulating explainability from SHAP base_score string-parsing quirks.
        booster = classifier.get_booster()
        dmatrix = xgb.DMatrix(X_transformed)
        contribs = np.asarray(booster.predict(dmatrix, pred_contribs=True), dtype=float)
        shap_matrix = contribs[:, :-1]
        base_value = float(np.mean(contribs[:, -1]))
        return shap_matrix, base_value, "xgb_pred_contribs"


def _map_to_parent_feature(transformed_name: str) -> str:
    """Map one-hot encoded dummy column names back to their parent raw feature."""
    for nominal_col in NOMINAL_COLS:
        if transformed_name.startswith(f"{nominal_col}_"):
            return nominal_col
    return transformed_name


def _group_shap_by_parent(
    shap_matrix: np.ndarray, feature_names: list[str]
) -> tuple[np.ndarray, list[str]]:
    """Aggregate one-hot dummy SHAP values per row into parent categorical features.

    Summing dummy contributions *per applicant* preserves exact log-odds additivity
    and prevents opposing dummy signs from inflating global ``mean(|SHAP|)``.
    """
    parent_order: list[str] = []
    parent_indices: dict[str, list[int]] = {}
    for idx, col_name in enumerate(feature_names):
        parent = _map_to_parent_feature(col_name)
        if parent not in parent_indices:
            parent_order.append(parent)
            parent_indices[parent] = []
        parent_indices[parent].append(idx)

    grouped = np.zeros((shap_matrix.shape[0], len(parent_order)), dtype=float)
    for out_idx, parent in enumerate(parent_order):
        grouped[:, out_idx] = shap_matrix[:, parent_indices[parent]].sum(axis=1)
    return grouped, parent_order


def explain_applicant(
    df_single_row: pd.DataFrame,
    pipeline: Pipeline,
    top_n: int = 8,
    low_cutoff: float | None = None,
    high_cutoff: float = DEFAULT_HIGH_CUTOFF,
) -> dict[str, Any]:
    """Generate a grouped local SHAP explanation and routing decision for one applicant."""
    if not isinstance(df_single_row, pd.DataFrame) or len(df_single_row) != 1:
        row_count = len(df_single_row) if isinstance(df_single_row, pd.DataFrame) else "non-DataFrame"
        raise ValueError(f"explain_applicant expects a 1-row DataFrame, got {row_count}.")
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}.")

    effective_low = DEFAULT_LOW_CUTOFF if low_cutoff is None else float(low_cutoff)
    risk_score = float(predict_risk_score(df_single_row, pipeline)[0])
    decision = route_decision(risk_score, low_cutoff=effective_low, high_cutoff=high_cutoff)

    X_engineered, X_transformed, feature_names, classifier = _transform_for_model(
        df_single_row, pipeline
    )
    shap_matrix, base_value, explainer_method = _compute_raw_shap(X_transformed, classifier)
    grouped_shap, parent_names = _group_shap_by_parent(shap_matrix, feature_names)
    row_shap = grouped_shap[0]

    contributions: list[dict[str, Any]] = []
    for idx, feature_name in enumerate(parent_names):
        shap_val = float(row_shap[idx])
        raw_val = _to_json_scalar(X_engineered.iloc[0][feature_name])
        if isinstance(raw_val, float):
            raw_val = round(raw_val, 6)
        direction = (
            "increases_risk"
            if shap_val > 0
            else "reduces_risk"
            if shap_val < 0
            else "neutral"
        )
        contributions.append(
            {
                "feature": feature_name,
                "raw_value": raw_val,
                "shap_value": round(shap_val, 6),
                "abs_shap_value": round(abs(shap_val), 6),
                "direction": direction,
            }
        )

    contributions.sort(key=lambda item: item["abs_shap_value"], reverse=True)
    top_risk_increasers = [
        item for item in contributions if item["shap_value"] > 0
    ][:top_n]
    top_risk_reducers = sorted(
        [item for item in contributions if item["shap_value"] < 0],
        key=lambda item: item["shap_value"],
    )[:top_n]

    return {
        "risk_score": decision["risk_score"],
        "decision_tier": decision["decision_tier"],
        "risk_band": decision["risk_band"],
        "base_value": round(float(base_value), 6),
        "explainer_method": explainer_method,
        "contributions": contributions,
        "top_risk_increasers": top_risk_increasers,
        "top_risk_reducers": top_risk_reducers,
    }


def compute_global_shap(
    X_sample: pd.DataFrame, pipeline: Pipeline
) -> list[dict[str, Any]]:
    """Compute global feature importance as mean ``|SHAP|`` after per-row grouping."""
    _, X_transformed, feature_names, classifier = _transform_for_model(X_sample, pipeline)
    shap_matrix, _, _ = _compute_raw_shap(X_transformed, classifier)
    grouped_shap, parent_names = _group_shap_by_parent(shap_matrix, feature_names)

    mean_abs = np.mean(np.abs(grouped_shap), axis=0)
    total = float(np.sum(mean_abs))

    ranking: list[dict[str, Any]] = []
    for idx, feature_name in enumerate(parent_names):
        value = float(mean_abs[idx])
        share_pct = (value / total * 100.0) if total > 0 else 0.0
        ranking.append(
            {
                "feature": feature_name,
                "mean_abs_shap": round(value, 6),
                "share_of_total_pct": round(share_pct, 2),
            }
        )
    ranking.sort(key=lambda item: item["mean_abs_shap"], reverse=True)
    return ranking


def generate_what_if_suggestions(
    applicant_dict: dict[str, Any],
    pipeline: Pipeline,
    low_cutoff: float = DEFAULT_LOW_CUTOFF,
    high_cutoff: float = DEFAULT_HIGH_CUTOFF,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Simulate realistic single-variable changes to reduce risk for flagged applicants."""
    _validate_cutoffs(low_cutoff, high_cutoff)
    base_df = pd.DataFrame([applicant_dict])
    current_score = float(predict_risk_score(base_df, pipeline)[0])
    current_decision = route_decision(
        current_score, low_cutoff=low_cutoff, high_cutoff=high_cutoff
    )
    if current_decision["decision_tier"] == TIER_AUTO_APPROVE:
        return []

    tier_rank = {
        TIER_AUTO_APPROVE: 0,
        TIER_MANUAL_REVIEW: 1,
        TIER_AUTO_REJECT: 2,
    }

    candidates: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    seen_changes: set[tuple[str, Any]] = set()

    def _add_candidate(label: str, feature: str, original_val: Any, new_val: Any) -> None:
        key = (feature, new_val)
        if key in seen_changes or new_val == original_val:
            return
        seen_changes.add(key)
        row_copy = dict(applicant_dict)
        row_copy[feature] = new_val
        candidate_rows.append(row_copy)
        candidates.append(
            {
                "scenario": label,
                "feature": feature,
                "original_value": _to_json_scalar(original_val),
                "new_value": _to_json_scalar(new_val),
            }
        )

    # Loan amount reductions (floored at dataset minimum of $500).
    orig_loan = pd.to_numeric(pd.Series([applicant_dict.get("loan_amnt")]), errors="coerce").iloc[0]
    if pd.notna(orig_loan) and float(orig_loan) > 500:
        for pct in (15, 30, 50):
            new_loan = int(max(500, round(float(orig_loan) * (1.0 - pct / 100.0))))
            _add_candidate(
                f"Reduce loan amount by {pct}% (to ${new_loan:,})",
                "loan_amnt",
                int(round(float(orig_loan))),
                new_loan,
            )

    # Interest rate reductions (floored at 1.0% APR).
    orig_rate = pd.to_numeric(
        pd.Series([applicant_dict.get("loan_int_rate")]), errors="coerce"
    ).iloc[0]
    if pd.notna(orig_rate) and float(orig_rate) > 1.0:
        for delta_pp in (2.0, 4.0):
            new_rate = round(max(1.0, float(orig_rate) - delta_pp), 2)
            _add_candidate(
                f"Reduce interest rate by {delta_pp:.0f} pp (to {new_rate:.2f}%)",
                "loan_int_rate",
                round(float(orig_rate), 2),
                new_rate,
            )

    # Annual income increases.
    orig_income = pd.to_numeric(
        pd.Series([applicant_dict.get("person_income")]), errors="coerce"
    ).iloc[0]
    if pd.notna(orig_income) and float(orig_income) > 0:
        for pct in (20, 40):
            new_income = int(round(float(orig_income) * (1.0 + pct / 100.0)))
            _add_candidate(
                f"Increase annual income by {pct}% (to ${new_income:,})",
                "person_income",
                int(round(float(orig_income))),
                new_income,
            )

    # Credit grade improvements (1-2 notches toward grade A).
    orig_grade = applicant_dict.get("loan_grade")
    if orig_grade in LOAN_GRADE_ORDER:
        grade_idx = LOAN_GRADE_ORDER.index(orig_grade)
        for notches in (1, 2):
            if grade_idx - notches >= 0:
                new_grade = LOAN_GRADE_ORDER[grade_idx - notches]
                notch_word = "notch" if notches == 1 else "notches"
                _add_candidate(
                    f"Improve loan grade by {notches} {notch_word} ({orig_grade} -> {new_grade})",
                    "loan_grade",
                    orig_grade,
                    new_grade,
                )

    if not candidate_rows:
        return []

    candidate_scores = predict_risk_score(pd.DataFrame(candidate_rows), pipeline)
    results: list[dict[str, Any]] = []
    for meta, new_score_raw in zip(candidates, candidate_scores):
        new_score = float(new_score_raw)
        delta = new_score - current_score
        if delta >= 0:
            continue
        new_decision = route_decision(
            new_score, low_cutoff=low_cutoff, high_cutoff=high_cutoff
        )
        results.append(
            {
                **meta,
                "current_risk_score": round(current_score, 6),
                "new_risk_score": round(new_score, 6),
                "risk_delta": round(delta, 6),
                "new_decision_tier": new_decision["decision_tier"],
                "tier_improved": tier_rank[new_decision["decision_tier"]]
                < tier_rank[current_decision["decision_tier"]],
            }
        )

    results.sort(key=lambda item: item["risk_delta"])
    return results[:top_k]


def score_batch(
    df_raw: pd.DataFrame,
    pipeline: Pipeline,
    low_cutoff: float = DEFAULT_LOW_CUTOFF,
    high_cutoff: float = DEFAULT_HIGH_CUTOFF,
) -> pd.DataFrame:
    """Validate and score a batch DataFrame, appending risk score and routing tier."""
    _validate_cutoffs(low_cutoff, high_cutoff)
    _validate_required_columns(df_raw)

    scored = df_raw.copy()
    risk_scores = predict_risk_score(scored, pipeline)
    tiers = [
        route_decision(float(score), low_cutoff=low_cutoff, high_cutoff=high_cutoff)[
            "decision_tier"
        ]
        for score in risk_scores
    ]
    scored["default_risk_score"] = np.round(risk_scores, 6)
    scored["decision_tier"] = tiers
    return scored


def _audit_dimension(
    df: pd.DataFrame,
    group_col: str,
    group_order: list[str] | None = None,
    min_ref_size: int = MIN_REFERENCE_SEGMENT_SIZE,
) -> tuple[list[dict[str, Any]], str | None]:
    """Compute approval rates, default recall, and stabilized disparate impact ratios."""
    if group_order is not None:
        categories = [label for label in group_order if label in set(df[group_col].dropna())]
    else:
        categories = sorted(df[group_col].dropna().astype(str).unique().tolist())

    rows: list[dict[str, Any]] = []
    for label in categories:
        subset = df.loc[df[group_col].astype(str) == label]
        count = int(len(subset))
        if count == 0:
            continue

        actual_defaults = int((subset["y_true"] == 1).sum())
        caught_defaults = int(
            ((subset["y_true"] == 1) & (subset["decision_tier"] != TIER_AUTO_APPROVE)).sum()
        )
        auto_approve_rate = float((subset["decision_tier"] == TIER_AUTO_APPROVE).mean())
        manual_review_rate = float((subset["decision_tier"] == TIER_MANUAL_REVIEW).mean())
        auto_reject_rate = float((subset["decision_tier"] == TIER_AUTO_REJECT).mean())
        default_recall = (
            round(float(caught_defaults / actual_defaults), 4)
            if actual_defaults > 0
            else None
        )

        rows.append(
            {
                "segment": label,
                "count": count,
                "small_sample_warning": count < min_ref_size,
                "actual_default_rate": round(float(subset["y_true"].mean()), 4),
                "auto_approve_rate": round(auto_approve_rate, 4),
                "manual_review_rate": round(manual_review_rate, 4),
                "auto_reject_rate": round(auto_reject_rate, 4),
                "default_recall_at_low_cutoff": default_recall,
                "disparate_impact_ratio": None,
            }
        )

    # Use only well-populated subgroups (count >= 100) for the reference max rate
    # so tiny noisy buckets (e.g., OTHER, n=23) cannot skew ratios for major segments.
    eligible = [row for row in rows if row["count"] >= min_ref_size]
    reference_segment: str | None = None
    if eligible:
        ref_row = max(eligible, key=lambda row: row["auto_approve_rate"])
        max_rate = float(ref_row["auto_approve_rate"])
        if max_rate > 0:
            reference_segment = str(ref_row["segment"])
            for row in rows:
                row["disparate_impact_ratio"] = round(
                    float(row["auto_approve_rate"] / max_rate), 4
                )

    return rows, reference_segment


def audit_segments(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    risk_scores: np.ndarray,
    low_cutoff: float = DEFAULT_LOW_CUTOFF,
    high_cutoff: float = DEFAULT_HIGH_CUTOFF,
) -> dict[str, Any]:
    """Run holdout fairness and underwriting-rate audit across key borrower segments."""
    _validate_cutoffs(low_cutoff, high_cutoff)
    audit_df = X_test.copy().reset_index(drop=True)
    audit_df["y_true"] = pd.Series(y_test).reset_index(drop=True).astype(int)
    audit_df["risk_score"] = np.asarray(risk_scores, dtype=float)
    audit_df["decision_tier"] = [
        route_decision(float(score), low_cutoff=low_cutoff, high_cutoff=high_cutoff)[
            "decision_tier"
        ]
        for score in risk_scores
    ]
    audit_df["age_group"] = pd.cut(
        audit_df["person_age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
    ).astype(str)

    age_rows, age_ref = _audit_dimension(audit_df, "age_group", group_order=AGE_LABELS)
    home_rows, home_ref = _audit_dimension(
        audit_df,
        "person_home_ownership",
        group_order=["RENT", "MORTGAGE", "OWN", "OTHER"],
    )
    intent_rows, intent_ref = _audit_dimension(audit_df, "loan_intent", group_order=None)

    return {
        "min_reference_segment_size": MIN_REFERENCE_SEGMENT_SIZE,
        "reference_segments": {
            "age_group": age_ref,
            "person_home_ownership": home_ref,
            "loan_intent": intent_ref,
        },
        "age_group": age_rows,
        "person_home_ownership": home_rows,
        "loan_intent": intent_rows,
    }


def _select_demo_personas(
    X_test: pd.DataFrame,
    risk_scores: np.ndarray,
    low_cutoff: float,
    high_cutoff: float,
) -> dict[str, dict[str, Any]]:
    """Select 3 representative complete (non-null) X_test profiles, one per tier."""
    tiers = np.asarray(
        [
            route_decision(float(s), low_cutoff=low_cutoff, high_cutoff=high_cutoff)[
                "decision_tier"
            ]
            for s in risk_scores
        ]
    )
    complete_mask = ~X_test.isna().any(axis=1).to_numpy()
    tier_keys = [
        ("auto_approve", TIER_AUTO_APPROVE),
        ("manual_review", TIER_MANUAL_REVIEW),
        ("auto_reject", TIER_AUTO_REJECT),
    ]

    personas: dict[str, dict[str, Any]] = {}
    for key, tier_label in tier_keys:
        matching_idx = np.where((tiers == tier_label) & complete_mask)[0]
        if len(matching_idx) == 0:
            matching_idx = np.where(tiers == tier_label)[0]
        if len(matching_idx) == 0:
            continue

        tier_scores = risk_scores[matching_idx]
        target_score = float(np.median(tier_scores))
        chosen_pos = int(matching_idx[np.argmin(np.abs(tier_scores - target_score))])
        row_series = X_test.iloc[chosen_pos]
        features = {
            col: _to_json_scalar(row_series[col]) for col in REQUIRED_INPUT_COLS
        }
        personas[key] = {
            "label": tier_label,
            "risk_score": round(float(risk_scores[chosen_pos]), 6),
            "decision_tier": tier_label,
            "features": features,
        }
    return personas


def _print_segment_table(title: str, rows: list[dict[str, Any]], ref_seg: str | None) -> None:
    """Pretty-print a segment fairness and underwriting-rate table."""
    print(f"\n=== SEGMENT AUDIT: {title} (DI ref n>={MIN_REFERENCE_SEGMENT_SIZE}: {ref_seg}) ===")
    header = (
        f"{'Segment':<18} {'Count':>6} {'Default%':>9} {'Approve%':>9} "
        f"{'Review%':>8} {'Reject%':>8} {'Recall@Low':>11} {'DI Ratio':>9}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        flag = "*" if row["small_sample_warning"] else " "
        recall_str = (
            f"{row['default_recall_at_low_cutoff'] * 100:>10.2f}%"
            if row["default_recall_at_low_cutoff"] is not None
            else f"{'N/A':>11}"
        )
        di_str = (
            f"{row['disparate_impact_ratio']:>9.4f}"
            if row["disparate_impact_ratio"] is not None
            else f"{'N/A':>9}"
        )
        print(
            f"{row['segment'] + flag:<18} {row['count']:>6,} "
            f"{row['actual_default_rate'] * 100:>8.2f}% "
            f"{row['auto_approve_rate'] * 100:>8.2f}% "
            f"{row['manual_review_rate'] * 100:>7.2f}% "
            f"{row['auto_reject_rate'] * 100:>7.2f}% "
            f"{recall_str} {di_str}"
        )
    if any(row["small_sample_warning"] for row in rows):
        print(f"  * small_sample_warning (count < {MIN_REFERENCE_SEGMENT_SIZE}); excluded from DI reference max.")


def main() -> None:
    """Build and persist global SHAP, segment fairness audit, and demo personas."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = load_pipeline()
    metrics = load_metrics()
    low_cutoff, high_cutoff = get_default_cutoffs(metrics)

    X, y, _ = load_and_clean_data()
    _, X_test, _, y_test = split_data(X, y)
    test_scores = predict_risk_score(X_test, pipeline)

    # Stratified 1,000-row sample of holdout X_test for global SHAP stability.
    sample_n = min(GLOBAL_SHAP_SAMPLE_SIZE, len(X_test))
    X_shap_sample, _, _, _ = train_test_split(
        X_test,
        y_test,
        train_size=sample_n,
        random_state=RANDOM_STATE,
        stratify=y_test,
    )
    _, X_shap_trans, _, clf = _transform_for_model(X_shap_sample, pipeline)
    _, _, explainer_method = _compute_raw_shap(X_shap_trans[:1], clf)
    global_shap = compute_global_shap(X_shap_sample, pipeline)

    segment_audit = audit_segments(
        X_test, y_test, test_scores, low_cutoff=low_cutoff, high_cutoff=high_cutoff
    )
    demo_personas = _select_demo_personas(
        X_test, test_scores, low_cutoff=low_cutoff, high_cutoff=high_cutoff
    )

    summary_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "winning_model_name": metrics["winning_model"]["name"],
        "score_calibration_note": (
            "XGBoost used scale_pos_weight; model outputs are default risk ranking "
            "scores rather than strictly calibrated probabilities."
        ),
        "cutoffs": {
            "low_cutoff": low_cutoff,
            "high_cutoff": high_cutoff,
            "tiers": {
                "auto_approve": f"< {low_cutoff:.2f}",
                "manual_review": f"{low_cutoff:.2f} to < {high_cutoff:.2f}",
                "auto_reject": f">= {high_cutoff:.2f}",
            },
        },
        "explainer_method": explainer_method,
        "global_shap_sample_size": int(len(X_shap_sample)),
        "global_shap": global_shap,
        "segment_audit": segment_audit,
        "demo_personas": demo_personas,
    }

    # Disallow NaN/Infinity tokens so downstream JSON parsers never fail.
    with EXPLAIN_SUMMARY_PATH.open("w", encoding="utf-8") as file_obj:
        json.dump(summary_payload, file_obj, indent=2, allow_nan=False)

    size_bytes = EXPLAIN_SUMMARY_PATH.stat().st_size
    print(f"=== 1. ARTIFACT SAVED ===")
    print(
        f"Saved {EXPLAIN_SUMMARY_PATH.relative_to(PROJECT_ROOT)} "
        f"({size_bytes:,} bytes) | explainer={explainer_method} | "
        f"cutoffs=({low_cutoff:.2f}, {high_cutoff:.2f})"
    )

    print(f"\n=== 2. TOP 8 GLOBAL SHAP FEATURES (n={len(X_shap_sample)} stratified X_test) ===")
    print(f"{'Rank':<5} {'Feature':<28} {'Mean |SHAP|':>12} {'Share %':>9}")
    print("-" * 57)
    for rank, entry in enumerate(global_shap[:8], start=1):
        print(
            f"{rank:<5} {entry['feature']:<28} "
            f"{entry['mean_abs_shap']:>12.5f} {entry['share_of_total_pct']:>8.2f}%"
        )

    # 3. Single-applicant verification on highest-risk row of data/sample_batch.csv.
    with SAMPLE_BATCH_PATH.open("r", encoding="utf-8", newline="") as file_obj:
        sample_batch = pd.read_csv(file_obj)
    scored_batch = score_batch(
        sample_batch, pipeline, low_cutoff=low_cutoff, high_cutoff=high_cutoff
    )
    high_risk_idx = int(scored_batch["default_risk_score"].idxmax())
    high_risk_row = sample_batch.iloc[[high_risk_idx]]
    explanation = explain_applicant(
        high_risk_row,
        pipeline,
        top_n=8,
        low_cutoff=low_cutoff,
        high_cutoff=high_cutoff,
    )
    suggestions = generate_what_if_suggestions(
        high_risk_row.iloc[0].to_dict(),
        pipeline,
        low_cutoff=low_cutoff,
        high_cutoff=high_cutoff,
    )

    print(f"\n=== 3. SINGLE-APPLICANT EXPLANATION (sample_batch row #{high_risk_idx}) ===")
    print(
        f"Risk Score: {explanation['risk_score']:.4f} | "
        f"Tier: {explanation['decision_tier']} ({explanation['risk_band']}) | "
        f"Base (log-odds): {explanation['base_value']:.4f}"
    )
    print("Top 3 Risk Increasers:")
    for item in explanation["top_risk_increasers"][:3]:
        print(
            f"  + {item['feature']} = {item['raw_value']} "
            f"(SHAP: +{item['shap_value']:.4f})"
        )
    print("Top 2 Risk Reducers:")
    for item in explanation["top_risk_reducers"][:2]:
        print(
            f"  - {item['feature']} = {item['raw_value']} "
            f"(SHAP: {item['shap_value']:.4f})"
        )
    print("Top What-If Suggestion:")
    if suggestions:
        top_s = suggestions[0]
        print(
            f"  -> {top_s['scenario']}: score {top_s['current_risk_score']:.4f} -> "
            f"{top_s['new_risk_score']:.4f} (delta {top_s['risk_delta']:+.4f}, "
            f"tier: {top_s['new_decision_tier']})"
        )
    else:
        print("  -> No risk-reducing suggestion found.")

    print(f"\n=== 4. BATCH SCORING TIER BREAKDOWN ({len(scored_batch)} rows of sample_batch.csv) ===")
    tier_counts = scored_batch["decision_tier"].value_counts()
    for tier in (TIER_AUTO_APPROVE, TIER_MANUAL_REVIEW, TIER_AUTO_REJECT):
        cnt = int(tier_counts.get(tier, 0))
        print(f"  {tier:<15}: {cnt:>2} ({cnt / len(scored_batch) * 100:5.1f}%)")

    _print_segment_table(
        "AGE GROUP",
        segment_audit["age_group"],
        segment_audit["reference_segments"]["age_group"],
    )
    _print_segment_table(
        "HOME OWNERSHIP",
        segment_audit["person_home_ownership"],
        segment_audit["reference_segments"]["person_home_ownership"],
    )


if __name__ == "__main__":
    main()
