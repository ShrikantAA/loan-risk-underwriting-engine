# Project Rules — Loan Risk & Underwriting Engine

## 1. Architecture & Separation of Concerns
- Keep all data cleaning, feature engineering, training, and explainability logic strictly inside `src/`.
- `app.py` is strictly the Streamlit UI layer — zero model training or raw preprocessing logic in `app.py`.
- Any custom Scikit-Learn transformer used inside a pickled `Pipeline` MUST live in `src/features.py` (never defined inside `src/train.py` under `__main__`, so `joblib.load()` never breaks in `app.py` or `pytest`).

## 2. Strict Machine Learning Hygiene (Zero Data Leakage)
- Target column is `loan_status` (`1 = Default / High Risk`, `0 = Non-Default / Safe`).
- NEVER impute missing target values; always drop rows with null `loan_status`.
- Always run `train_test_split(..., test_size=0.2, random_state=42, stratify=y)` BEFORE fitting any imputer, encoder, scaler, or model.
- Bundle all feature transforms, imputation, encoding, scaling, and the classifier inside a single `sklearn.pipeline.Pipeline` + `ColumnTransformer`.
- Tune hyperparameters and decision thresholds using Stratified K-Fold CV on `X_train` ONLY — never tune on `X_test`.

## 3. Coding & Security Standards
- Use Python type hints on all functions, `pathlib.Path` for OS-independent file paths, and `with` context managers for file I/O.
- Add concise docstrings and comments explaining *why* each ML decision was made (not trivial syntax comments).
- Never hardcode fabricated metrics. Every number displayed in `app.py` or `README.md` must be read from real saved artifacts (`models/metrics.json`).
- Keep `.venv/`, `__pycache__/`, `.env`, and temporary files out of Git via `.gitignore`.