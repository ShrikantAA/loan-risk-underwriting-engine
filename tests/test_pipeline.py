"""Focused read-only pytest verification suite for data hygiene, inference, and SHAP.

Run from the project root via ``.venv/bin/python -m pytest -v``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.data_prep import load_and_clean_data, split_data
from src.explain import (
    SAMPLE_BATCH_PATH,
    TIER_AUTO_APPROVE,
    TIER_AUTO_REJECT,
    TIER_MANUAL_REVIEW,
    explain_applicant,
    load_pipeline,
    predict_risk_score,
    route_decision,
    score_batch,
)


@pytest.fixture(scope="module")
def loaded_pipeline():
    """Load the persisted end-to-end Pipeline once for all read-only tests."""
    return load_pipeline()


@pytest.fixture(scope="module")
def sample_batch() -> pd.DataFrame:
    """Load the 30-row demo batch CSV (features only)."""
    with SAMPLE_BATCH_PATH.open("r", encoding="utf-8", newline="") as file_obj:
        return pd.read_csv(file_obj)


def test_data_cleaning_audit() -> None:
    """Verify cleaning drops loan_percent_income, duplicates, anomalies, and null targets."""
    X, y, audit = load_and_clean_data()

    assert "loan_percent_income" not in X.columns
    assert "loan_status" not in X.columns
    assert audit["null_target_removed"] == 0
    assert audit["duplicates_removed"] == 165
    assert audit["anomalies_removed"] == 7
    assert audit["final_rows"] == 32409
    assert len(X) == 32409
    assert len(y) == 32409
    assert int(y.isna().sum()) == 0


def test_stratified_split_no_overlap() -> None:
    """Verify deterministic 80/20 stratified split has disjoint train and test indices."""
    X, y, _ = load_and_clean_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    assert len(X_train) == 25927
    assert len(X_test) == 6482
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert abs(float(y_train.mean()) - float(y_test.mean())) < 1e-3


def test_pipeline_load_and_bounds(loaded_pipeline, sample_batch: pd.DataFrame) -> None:
    """Verify serialized pipeline unpickles cleanly and emits finite [0, 1] scores."""
    scores = predict_risk_score(sample_batch, loaded_pipeline)

    assert scores.shape == (len(sample_batch),)
    assert np.all(np.isfinite(scores))
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_contradictory_loan_percent_income_ignored(
    loaded_pipeline, sample_batch: pd.DataFrame
) -> None:
    """Verify redundant loan_percent_income is ignored even when wildly contradictory."""
    baseline_scores = predict_risk_score(sample_batch, loaded_pipeline)

    noisy_batch = sample_batch.copy()
    noisy_batch["loan_percent_income"] = 0.99
    noisy_scores = predict_risk_score(noisy_batch, loaded_pipeline)

    assert np.allclose(baseline_scores, noisy_scores)


def test_unseen_categories_and_nulls_safe(loaded_pipeline) -> None:
    """Verify unseen categorical values and missing numeric fields do not crash inference."""
    edge_row = pd.DataFrame(
        [
            {
                "person_age": 31,
                "person_income": 55000,
                "person_home_ownership": "SPACE_STATION",
                "person_emp_length": np.nan,
                "loan_intent": "UNKNOWN_INTENT",
                "loan_grade": "Z",
                "loan_amnt": 12000,
                "loan_int_rate": np.nan,
                "cb_person_default_on_file": "MAYBE",
                "cb_person_cred_hist_length": 5,
            }
        ]
    )

    scores = predict_risk_score(edge_row, loaded_pipeline)
    assert scores.shape == (1,)
    assert np.isfinite(scores[0])
    assert 0.0 <= float(scores[0]) <= 1.0


def test_shap_additivity_and_routing_boundaries(
    loaded_pipeline, sample_batch: pd.DataFrame
) -> None:
    """Verify grouped SHAP log-odds additivity and exact 3-tier cutoff boundaries."""
    explanation = explain_applicant(
        sample_batch.iloc[[0]], loaded_pipeline, low_cutoff=0.30, high_cutoff=0.50
    )
    grouped_shap_sum = sum(float(item["shap_value"]) for item in explanation["contributions"])
    reconstructed_score = 1.0 / (
        1.0 + math.exp(-(float(explanation["base_value"]) + grouped_shap_sum))
    )
    assert abs(reconstructed_score - float(explanation["risk_score"])) < 1e-4

    # Pass cutoffs explicitly so boundary tests remain decoupled from future retrains.
    assert route_decision(0.0, low_cutoff=0.30, high_cutoff=0.50)["decision_tier"] == TIER_AUTO_APPROVE
    assert route_decision(0.2999, low_cutoff=0.30, high_cutoff=0.50)["decision_tier"] == TIER_AUTO_APPROVE
    assert route_decision(0.30, low_cutoff=0.30, high_cutoff=0.50)["decision_tier"] == TIER_MANUAL_REVIEW
    assert route_decision(0.4999, low_cutoff=0.30, high_cutoff=0.50)["decision_tier"] == TIER_MANUAL_REVIEW
    assert route_decision(0.50, low_cutoff=0.30, high_cutoff=0.50)["decision_tier"] == TIER_AUTO_REJECT
    assert route_decision(0.95, low_cutoff=0.30, high_cutoff=0.50)["decision_tier"] == TIER_AUTO_REJECT


def test_batch_validation_and_extra_columns(
    loaded_pipeline, sample_batch: pd.DataFrame
) -> None:
    """Verify score_batch rejects missing required columns and ignores extra columns."""
    missing_cols_df = sample_batch.drop(columns=["loan_amnt", "loan_int_rate"])
    with pytest.raises(ValueError) as exc_info:
        score_batch(missing_cols_df, loaded_pipeline, low_cutoff=0.30, high_cutoff=0.50)
    error_message = str(exc_info.value)
    assert "loan_amnt" in error_message
    assert "loan_int_rate" in error_message

    baseline_scored = score_batch(
        sample_batch, loaded_pipeline, low_cutoff=0.30, high_cutoff=0.50
    )
    extra_cols_df = sample_batch.copy()
    extra_cols_df["loan_percent_income"] = 0.99
    extra_cols_df["loan_status"] = 1
    extra_scored = score_batch(
        extra_cols_df, loaded_pipeline, low_cutoff=0.30, high_cutoff=0.50
    )

    assert np.allclose(
        baseline_scored["default_risk_score"].to_numpy(),
        extra_scored["default_risk_score"].to_numpy(),
    )
    assert (baseline_scored["decision_tier"] == extra_scored["decision_tier"]).all()
