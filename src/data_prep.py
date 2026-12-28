"""Dataset loading, data-quality auditing, cleaning, and stratified splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.features import REDUNDANT_COLS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "credit_risk_dataset.csv"
TARGET_COL = "loan_status"

TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_and_clean_data(
    path: Path = DATA_PATH,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Load the credit risk CSV, remove invalid records, and return an audit summary.

    Cleaning rules preserve legitimate high-income borrowers and keep feature
    ``NaN`` values intact so downstream imputers are fit only on ``X_train``.
    """
    csv_path = Path(path)
    with csv_path.open("r", encoding="utf-8", newline="") as file_obj:
        df = pd.read_csv(file_obj)

    raw_rows = int(len(df))

    # Never impute missing targets; drop rows with null loan_status first.
    null_target_mask = df[TARGET_COL].isna()
    null_target_removed = int(null_target_mask.sum())
    df = df.loc[~null_target_mask].copy()

    # Exact duplicate rows distort CV folds and leak identical profiles across splits.
    rows_before_dedup = len(df)
    df = df.drop_duplicates().copy()
    duplicates_removed = int(rows_before_dedup - len(df))

    # Remove physically impossible ages or employment lengths; keep NaN emp_length
    # for fold-safe median imputation and preserve legitimate high-income applicants.
    age_lt_18 = df["person_age"] < 18
    age_gt_100 = df["person_age"] > 100
    impossible_age = age_lt_18 | age_gt_100
    impossible_emp = df["person_emp_length"].gt(60).fillna(False)
    anomaly_mask = impossible_age | impossible_emp
    anomalies_removed = int(anomaly_mask.sum())
    df = df.loc[~anomaly_mask].copy()

    # Drop pre-rounded loan_percent_income to eliminate ~0.99 collinearity with
    # engineered loan_to_income_ratio and avoid redundant user inputs in the UI.
    dropped_columns = [col for col in REDUNDANT_COLS if col in df.columns]
    df = df.drop(columns=dropped_columns)

    y = df[TARGET_COL].astype(int).reset_index(drop=True)
    X = df.drop(columns=[TARGET_COL]).reset_index(drop=True)

    final_rows = int(len(X))
    default_count = int((y == 1).sum())
    non_default_count = int((y == 0).sum())
    default_rate = float(default_count / final_rows) if final_rows else 0.0

    audit_stats: dict[str, Any] = {
        "source_file": str(csv_path.relative_to(PROJECT_ROOT))
        if csv_path.is_relative_to(PROJECT_ROOT)
        else str(csv_path),
        "raw_rows": raw_rows,
        "null_target_removed": null_target_removed,
        "duplicates_removed": duplicates_removed,
        "anomalies_removed": anomalies_removed,
        "anomaly_breakdown": {
            "person_age_lt_18": int(age_lt_18.sum()),
            "person_age_gt_100": int(age_gt_100.sum()),
            "person_emp_length_gt_60": int(impossible_emp.sum()),
        },
        "dropped_columns": dropped_columns,
        "final_rows": final_rows,
        "default_count": default_count,
        "non_default_count": non_default_count,
        "default_rate": round(default_rate, 6),
        "default_rate_pct": round(default_rate * 100.0, 2),
        "feature_missing_counts_post_clean": {
            col: int(count) for col, count in X.isna().sum().items() if count > 0
        },
        "input_columns": list(X.columns),
    }
    return X, y, audit_stats


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a deterministic stratified train/test split before any fitting."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
