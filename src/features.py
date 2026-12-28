"""Domain feature engineering transformer for credit default prediction.

Keeping this transformer in ``src/features.py`` ensures ``joblib.load()`` can
always resolve ``src.features.CreditFeatureEngineer`` outside ``src/train.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

REDUNDANT_COLS: list[str] = ["loan_percent_income"]

RAW_NUMERIC_COLS: list[str] = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "cb_person_cred_hist_length",
]

ENGINEERED_COLS: list[str] = [
    "loan_to_income_ratio",
    "annual_interest_burden",
    "emp_to_age_ratio",
    "cred_hist_to_age_ratio",
]

NUMERIC_COLS: list[str] = RAW_NUMERIC_COLS + ENGINEERED_COLS

ORDINAL_COLS: list[str] = ["loan_grade"]
LOAN_GRADE_ORDER: list[str] = ["A", "B", "C", "D", "E", "F", "G"]

NOMINAL_COLS: list[str] = [
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file",
]

REQUIRED_INPUT_COLS: list[str] = RAW_NUMERIC_COLS + ORDINAL_COLS + NOMINAL_COLS


def _to_float_array(series: pd.Series) -> np.ndarray:
    """Coerce a Series to float64 ndarray so None/pd.NA become np.nan safely."""
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add leakage-free credit underwriting ratios and drop redundant columns.

    Engineered features:
    - ``loan_to_income_ratio``: Principal relative to gross annual income; replaces
      the dataset's pre-rounded ``loan_percent_income`` (which drifts from
      ``loan_amnt / person_income`` on 388 rows) to measure true leverage.
    - ``annual_interest_burden``: Estimated first-year interest cost as a share
      of income; high-rate loans strain cash flow even when principal looks modest.
    - ``emp_to_age_ratio``: Share of an applicant's life spent employed; captures
      income continuity and career stability relative to borrower age.
    - ``cred_hist_to_age_ratio``: Credit file depth relative to age; distinguishes
      established borrowers from thin-file applicants with limited repayment history.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> CreditFeatureEngineer:
        """Validate required columns without learning any target or data statistics."""
        self._validate_columns(X)
        self.input_columns_: list[str] = [
            col for col in X.columns if col not in REDUNDANT_COLS
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``X`` without ``loan_percent_income`` plus 4 domain ratios.

        Uses ``np.maximum(..., 1.0)`` to prevent division by zero while allowing
        ``NaN`` inputs (for example missing ``loan_int_rate`` or
        ``person_emp_length``) to propagate cleanly to downstream imputers.
        """
        self._validate_columns(X)
        # Drop pre-rounded loan_percent_income if present in incoming batch CSVs
        # so it cannot introduce ~0.99 multicollinearity or contradict loan_amnt/income.
        out = X.copy().drop(columns=REDUNDANT_COLS, errors="ignore")

        loan_amnt = _to_float_array(out["loan_amnt"])
        person_income = _to_float_array(out["person_income"])
        loan_int_rate = _to_float_array(out["loan_int_rate"])
        person_emp_length = _to_float_array(out["person_emp_length"])
        person_age = _to_float_array(out["person_age"])
        cred_hist_length = _to_float_array(out["cb_person_cred_hist_length"])

        safe_income = np.maximum(person_income, 1.0)
        safe_age = np.maximum(person_age, 1.0)

        out["loan_to_income_ratio"] = loan_amnt / safe_income
        out["annual_interest_burden"] = (loan_amnt * (loan_int_rate / 100.0)) / safe_income
        out["emp_to_age_ratio"] = person_emp_length / safe_age
        out["cred_hist_to_age_ratio"] = cred_hist_length / safe_age
        return out

    def get_feature_names_out(
        self, input_features: list[str] | None = None
    ) -> np.ndarray:
        """Return output column names for sklearn pipeline introspection."""
        base_cols = (
            [c for c in input_features if c not in REDUNDANT_COLS]
            if input_features is not None
            else list(getattr(self, "input_columns_", REQUIRED_INPUT_COLS))
        )
        return np.asarray(base_cols + ENGINEERED_COLS, dtype=object)

    @staticmethod
    def _validate_columns(X: pd.DataFrame) -> None:
        """Ensure incoming input is a DataFrame containing all required raw columns."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                f"CreditFeatureEngineer expects a pandas DataFrame, got {type(X).__name__}."
            )
        missing = [col for col in REQUIRED_INPUT_COLS if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required columns for feature engineering: {missing}")
