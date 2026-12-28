# Loan Risk & Underwriting Engine

Leak-free machine learning underwriting pipeline and 4-tab Streamlit fintech app that scores loan default risk, routes borderline applicants to human reviewers, explains every decision with grouped SHAP values, and audits segment fairness.

*Live Demo: Deployment pending*

### Key Results TL;DR
- **Best model (unbiased nested 5×3 Stratified CV):** XGBoost reached **0.9454 ± 0.0013 CV ROC-AUC**, **0.9514 holdout ROC-AUC**, and **0.9118 PR-AUC** on 6,482 untouched test rows.
- **Cost-sensitive threshold tuning (OOF `X_train` only):** Moving the default cutoff from `0.50` to `0.30` cut missed defaults (**FN**) from **295 → 202 (-93)**, lifted recall from **79.20% → 85.75% (+6.56 pp)**, and lowered illustrative banking cost (`5×FN + 1×FP`) from **1,624 → 1,539 (-5.23%)**.
- **Domain feature impact:** 3 of the 4 engineered underwriting ratios ranked in the **Top 8 Global SHAP drivers** (`loan_to_income_ratio` #2 at `17.52%`, `annual_interest_burden` #7 at `3.07%`, and `emp_to_age_ratio` #8 at `2.90%`).

---

## Architecture

```text
data/credit_risk_dataset.csv  (32,581 raw rows, 12 cols)
            │
            ▼
src/data_prep.py              Drop null target, exact dups, impossible anomalies,
            │                 and redundant `loan_percent_income`; stratified 80/20 split
            ▼
src/features.py               CreditFeatureEngineer (4 ratios, NaN-safe, drops redundant col)
            │
            ▼
src/train.py                  4-model CV benchmark + nested 5x3 XGBoost search
            │                 + OOF X_train cost-threshold sweep (5*FN + 1*FP)
            ├──► models/pipeline.pkl       (single fitted sklearn Pipeline)
            ├──► models/metrics.json       (audit stats, benchmark, curves, sweep)
            └──► data/sample_batch.csv     (30 holdout rows, features only)
            │
            ▼
src/explain.py                3-tier routing, grouped TreeSHAP, what-if simulator,
            │                 batch scoring & holdout segment fairness audit
            └──► models/explain_summary.json  (global SHAP, fairness audit, demo personas)
            │
            ▼
app.py  (Streamlit UI only — zero training or raw preprocessing)
  ├── Tab 1: Single Applicant Underwriter  (risk gauge, badge, 4 ratios, local SHAP)
  ├── Tab 2: Interactive What-If Simulator (live sliders + top 3 single-change actions)
  ├── Tab 3: Batch CSV Underwriting        (upload/sample scoring, KPIs, CSV export)
  └── Tab 4: Model Card, Threshold Lab & Fairness
```

---

## Project Highlights & Data Cleaning Audit

All preprocessing, imputation, encoding, scaling, and classification live inside a single serialized `sklearn.pipeline.Pipeline` (`models/pipeline.pkl`) to eliminate train/serve skew and data leakage. Pre-rounded `loan_percent_income` (which diverges from `loan_amnt / person_income` by up to `0.093`) is dropped both during cleaning and inside `CreditFeatureEngineer.transform()` for incoming batch CSVs.

| Audit Step | Value |
| --- | ---: |
| Raw rows (`data/credit_risk_dataset.csv`) | `32,581` |
| Null `loan_status` removed *(never imputed)* | `0` |
| Exact duplicate rows removed | `165` |
| Impossible anomalies removed (`age < 18`: `0`, `age > 100`: `5`, `emp_length > 60`: `2`) | `7` |
| Redundant column dropped | `loan_percent_income` |
| Final clean rows *(legitimate high-income applicants retained)* | **`32,409`** |
| Target balance (`loan_status == 1` Defaults / `0` Non-Defaults) | `7,088` (`21.87%`) / `25,321` (`78.13%`) |
| Missing feature values kept for fold-safe median imputation | `person_emp_length`: `887`, `loan_int_rate`: `3,094` |
| Stratified split (`test_size=0.2`, `random_state=42`) | `25,927` train (`21.87%`) / `6,482` test (`21.88%`) |

---

## 4-Model Benchmark (`X_train` 5-Fold Stratified CV + Holdout `X_test`)

Every metric below is read verbatim from `models/metrics.json`. Classification metrics in the benchmark table are evaluated at threshold `0.50` on holdout `X_test`.

| Model | CV Strategy | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Precision (1) | Recall (1) | F1 (1) | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 5-fold StratifiedKFold | `0.8673 ± 0.0045` | `0.8687` | `0.6962` | `0.5171` | `0.7891` | `0.6248` | `0.7927` |
| Random Forest | 5-fold StratifiedKFold | `0.9301 ± 0.0032` | `0.9352` | `0.8914` | `0.8973` | `0.7638` | `0.8251` | `0.9292` |
| HistGradientBoosting | 5-fold StratifiedKFold | `0.9415 ± 0.0020` | `0.9489` | `0.9053` | `0.8217` | `0.7962` | `0.8087` | `0.9176` |
| **XGBoost ★** | Nested 5×3 StratifiedKFold (`n_iter=10`) | **`0.9454 ± 0.0013`** | **`0.9514`** | **`0.9118`** | `0.8829` | `0.7920` | **`0.8349`** | **`0.9315`** |

*Winning XGBoost parameters (`scale_pos_weight = 3.572663` from `X_train` only): `n_estimators=350`, `max_depth=8`, `learning_rate=0.05`, `subsample=0.9`, `colsample_bytree=1.0`, `min_child_weight=1`.*

### Holdout `X_test` Threshold Comparison (`0.50` vs. Cost-Optimized `0.30`)

The cutoff `0.30` was chosen exclusively on **out-of-fold `X_train` probabilities** minimizing illustrative banking cost `5 * FN + 1 * FP`, then evaluated once on untouched `X_test`:

| Setting | Threshold | Precision | Recall | F1 | Accuracy | TN | FP | FN | TP | Cost (`5×FN + 1×FP`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | `0.50` | `0.8829` | `0.7920` | `0.8349` | `0.9315` | `4,915` | `149` | `295` | `1,123` | `1,624` |
| **Cost-Optimized** | **`0.30`** | `0.6968` | **`0.8575`** | `0.7689` | `0.8872` | `4,535` | `529` | **`202`** | `1,216` | **`1,539`** |
| *Change (`0.30` vs. `0.50`)* | `-0.20` | `-0.1860` | **`+0.0656`** | `-0.0661` | `-0.0443` | `-380` | `+380` | **`-93`** | `+93` | **`-85` (`-5.23%`)** |

**3-Tier Underwriting Policy:** `< 0.30` → **Auto-Approve** · `0.30 – < 0.50` → **Manual Review** (human underwriter) · `>= 0.50` → **Auto-Reject**.

---

## Global SHAP Top 8 Feature Drivers

Computed via `shap.TreeExplainer` on a stratified `1,000`-row sample of `X_test` (`models/explain_summary.json`). One-hot dummy SHAP values are summed **per row** into their parent categorical feature before averaging `|SHAP|` to preserve log-odds additivity and prevent sign-cancellation distortion.

| Rank | Feature | Type | Mean \|SHAP\| | Share of Total |
| ---: | --- | --- | ---: | ---: |
| 1 | `loan_grade` | Ordinal raw | `1.0562` | `19.40%` |
| 2 | `loan_to_income_ratio` | **Engineered** | `0.9540` | `17.52%` |
| 3 | `person_income` | Numeric raw | `0.8886` | `16.32%` |
| 4 | `person_home_ownership` | Nominal (grouped) | `0.8215` | `15.09%` |
| 5 | `loan_intent` | Nominal (grouped) | `0.5861` | `10.77%` |
| 6 | `loan_int_rate` | Numeric raw | `0.2746` | `5.04%` |
| 7 | `annual_interest_burden` | **Engineered** | `0.1670` | `3.07%` |
| 8 | `emp_to_age_ratio` | **Engineered** | `0.1580` | `2.90%` |

---

## Segment & Fairness Audit (Holdout `X_test`, `n=6,482`)

Disparate Impact Ratio (`DI Ratio`) divides each subgroup's `Auto-Approve` rate by the highest `Auto-Approve` rate among **well-populated subgroups (`count >= 100`)** so small noisy buckets (`OTHER` `n=23`, `51+` `n=65`) cannot distort the benchmark.

- **Key risk & fairness takeaways:**
  - `RENT` (`n=3,275`) has a `DI Ratio` of **`0.6802`** relative to `OWN` (`92.12%` approved), reflecting a nearly 4× higher observed default rate (`31.39%` vs. `7.88%`).
  - `DEBTCONSOLIDATION` (`n=1,010`) has a `DI Ratio` of **`0.7800`** relative to `VENTURE` (`83.65%` approved), alongside a `29.31%` vs. `13.12%` observed default rate.
  - `MORTGAGE` (`n=2,651`) shows lower default recall at the `0.30` cutoff (**`70.26%`**) than `RENT` (`90.56%`) and `OWN` (`95.24%`), highlighting a concrete monitoring target for future calibration/re-weighting.
  - `*` marks **small-sample warnings (`count < 100`)** excluded from DI reference denominators: `51+` (`n=65`) and `OTHER` (`n=23`).

### Home Ownership *(DI reference: `OWN`)*
| Segment | Count | Actual Default % | Auto-Approve % | Manual Review % | Auto-Reject % | Recall@0.30 | DI Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `RENT` | `3,275` | `31.39%` | `62.66%` | `8.03%` | `29.31%` | `90.56%` | `0.6802` |
| `MORTGAGE` | `2,651` | `12.94%` | `82.08%` | `7.81%` | `10.11%` | `70.26%` | `0.8910` |
| `OWN` | `533` | `7.88%` | `92.12%` | `0.38%` | `7.50%` | `95.24%` | `1.0000` |
| `OTHER*` | `23` | `21.74%` | `78.26%` | `4.35%` | `17.39%` | `80.00%` | `0.8495` |

### Age Group *(DI reference: `36-50`)*
| Segment | Count | Actual Default % | Auto-Approve % | Manual Review % | Auto-Reject % | Recall@0.30 | DI Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `18-25` | `3,025` | `22.71%` | `71.50%` | `7.60%` | `20.89%` | `86.46%` | `0.9157` |
| `26-35` | `2,726` | `21.79%` | `73.59%` | `7.45%` | `18.97%` | `84.01%` | `0.9425` |
| `36-50` | `666` | `18.17%` | `78.08%` | `5.56%` | `16.37%` | `90.08%` | `1.0000` |
| `51+*` | `65` | `24.62%` | `73.85%` | `4.62%` | `21.54%` | `87.50%` | `0.9458` |

### Loan Intent *(DI reference: `VENTURE`)*
| Segment | Count | Actual Default % | Auto-Approve % | Manual Review % | Auto-Reject % | Recall@0.30 | DI Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DEBTCONSOLIDATION` | `1,010` | `29.31%` | `65.25%` | `7.43%` | `27.33%` | `88.18%` | `0.7800` |
| `EDUCATION` | `1,239` | `17.43%` | `77.89%` | `7.59%` | `14.53%` | `81.02%` | `0.9311` |
| `HOMEIMPROVEMENT` | `733` | `24.69%` | `68.21%` | `9.14%` | `22.65%` | `87.29%` | `0.8154` |
| `MEDICAL` | `1,241` | `27.88%` | `68.33%` | `6.37%` | `25.30%` | `85.26%` | `0.8169` |
| `PERSONAL` | `1,085` | `20.74%` | `72.17%` | `9.86%` | `17.97%` | `82.67%` | `0.8628` |
| `VENTURE` | `1,174` | `13.12%` | `83.65%` | `4.34%` | `12.01%` | `91.56%` | `1.0000` |

---

## Honest Limitations & Future Work

- **Public simulated dataset:** Trained on `laotse/credit-risk-dataset` (no real PII, no macroeconomic cycle or payment-timing features). Not suitable for production credit decisions.
- **Uncalibrated ranking scores:** Because XGBoost was trained with `scale_pos_weight = 3.572663`, outputs are **Default Risk Ranking Scores** rather than strictly calibrated real-world default probabilities. Future upgrade: wrap or post-process with `CalibratedClassifierCV` (isotonic or Platt scaling) and verify with Brier score / reliability curves.
- **Human-in-the-loop escalation:** Borderline applications (`0.30 – < 0.50`) are intentionally routed to **Manual Review** rather than automated accept/decline.
- **Illustrative cost assumptions:** The `5 * FN + 1 * FP` ratio is a portfolio demonstration; real lenders should substitute expected Loss Given Default (LGD) minus expected interest margin.
- **Subgroup monitoring:** Investigate lower recall on `MORTGAGE` (`70.26%`) and collect additional data before drawing conclusions on small cohorts (`OTHER`, `51+`).

---

## Quickstart

```bash
# 1. Install dependencies (inside an active virtual environment)
.venv/bin/pip install -r requirements.txt

# 2. Train pipeline, run benchmark & OOF threshold sweep, save models/*
.venv/bin/python src/train.py

# 3. Generate grouped global SHAP, segment audit, and demo personas
.venv/bin/python src/explain.py

# 4. Run read-only pytest verification suite (7 checks)
.venv/bin/python -m pytest -v

# 5. Launch the 4-tab Streamlit app locally
.venv/bin/streamlit run app.py
```

### Streamlit Community Cloud Deployment Note
`models/pipeline.pkl` was serialized with **Python `3.14.6`**, `scikit-learn 1.10.0`, `pandas 3.1.2`, `numpy 2.5.5`, `xgboost 3.5.0`, `shap 0.54.1`, `plotly 7.3.0`, `streamlit 1.69.0`, and `joblib 1.6.0`, while `requirements.txt` currently lists unpinned package names. Before deploying to Streamlit Community Cloud, match the Cloud runtime Python version and consider pinning compatible versions (or retraining `models/pipeline.pkl` in the exact target Cloud runtime) so `joblib.load()` never encounters pickle/ABI mismatches.
