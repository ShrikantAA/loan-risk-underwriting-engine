"""Streamlit fintech UI for the Loan Risk & Underwriting Engine.

Strictly the presentation layer (per ``AGENTS.md``): all preprocessing,
feature engineering, scoring, SHAP explainability, what-if simulation, and
batch validation live inside ``src/``.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.explain import (
    EXPLAIN_SUMMARY_PATH,
    METRICS_PATH,
    PIPELINE_PATH,
    SAMPLE_BATCH_PATH,
    TIER_AUTO_APPROVE,
    TIER_AUTO_REJECT,
    TIER_MANUAL_REVIEW,
    explain_applicant,
    generate_what_if_suggestions,
    get_default_cutoffs,
    load_metrics,
    load_pipeline,
    predict_risk_score,
    route_decision,
    score_batch,
)
from src.features import LOAN_GRADE_ORDER

# Must be the first Streamlit call in the script.
st.set_page_config(
    page_title="Loan Risk & Underwriting Engine",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#1B365D"
SLATE_TEXT = "#0F172A"
SLATE_MUTED = "#475569"
GRID_COLOR = "#CBD5E1"
EMERALD = "#059669"
EMERALD_BG = "#ECFDF5"
AMBER = "#D97706"
AMBER_BG = "#FFFBEB"
RED = "#DC2626"
RED_BG = "#FEF2F2"

HOME_OWNERSHIP_OPTIONS: list[str] = ["RENT", "MORTGAGE", "OWN", "OTHER"]
LOAN_INTENT_OPTIONS: list[str] = [
    "DEBTCONSOLIDATION",
    "EDUCATION",
    "HOMEIMPROVEMENT",
    "MEDICAL",
    "PERSONAL",
    "VENTURE",
]
DEFAULT_ON_FILE_OPTIONS: list[str] = ["N", "Y"]

FEATURE_DISPLAY_LABELS: dict[str, str] = {
    "loan_grade": "Loan Grade",
    "loan_to_income_ratio": "Loan-to-Income Ratio",
    "person_income": "Annual Income",
    "person_home_ownership": "Home Ownership",
    "loan_intent": "Loan Purpose",
    "loan_int_rate": "Interest Rate (%)",
    "annual_interest_burden": "Annual Interest Burden",
    "emp_to_age_ratio": "Employment / Age Ratio",
    "person_emp_length": "Employment Length (yrs)",
    "person_age": "Applicant Age",
    "loan_amnt": "Loan Amount",
    "cred_hist_to_age_ratio": "Credit History / Age Ratio",
    "cb_person_cred_hist_length": "Credit History Length (yrs)",
    "cb_person_default_on_file": "Prior Default on File",
}

TIER_COLORS: dict[str, tuple[str, str]] = {
    TIER_AUTO_APPROVE: (EMERALD, EMERALD_BG),
    TIER_MANUAL_REVIEW: (AMBER, AMBER_BG),
    TIER_AUTO_REJECT: (RED, RED_BG),
}

st.markdown(
    f"""
    <style>
    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }}
    .decision-banner {{
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 0.75rem;
        border-left: 6px solid {NAVY};
    }}
    .decision-title {{
        font-size: 1.15rem;
        font-weight: 700;
        margin: 0 0 2px 0;
    }}
    .decision-desc {{
        font-size: 0.92rem;
        margin: 0;
        color: {SLATE_TEXT};
    }}
    .sidebar-meta {{
        background-color: #FFFFFF;
        border: 1px solid #DCE3EC;
        border-radius: 8px;
        padding: 10px 12px;
        font-size: 0.85rem;
        line-height: 1.5;
        margin-top: 0.4rem;
    }}
    .footer-note {{
        border-top: 1px solid #CBD5E1;
        margin-top: 2rem;
        padding-top: 0.9rem;
        font-size: 0.82rem;
        color: {SLATE_MUTED};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading underwriting model pipeline...")
def _get_pipeline() -> Any:
    """Load and cache the serialized sklearn Pipeline once per server session."""
    return load_pipeline(PIPELINE_PATH)


@st.cache_data(show_spinner=False)
def _get_metrics() -> dict[str, Any]:
    """Load and cache model benchmark, audit, and threshold metrics from disk."""
    return load_metrics(METRICS_PATH)


@st.cache_data(show_spinner=False)
def _get_explain_summary() -> dict[str, Any]:
    """Load and cache global SHAP, fairness audit, and demo personas from disk."""
    with EXPLAIN_SUMMARY_PATH.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


@st.cache_data(show_spinner=False)
def _get_sample_batch() -> pd.DataFrame:
    """Load and cache the 30-row demo batch CSV (features only)."""
    with SAMPLE_BATCH_PATH.open("r", encoding="utf-8", newline="") as file_obj:
        return pd.read_csv(file_obj)


def _format_feature_label(name: str) -> str:
    """Map raw column names to readable fintech display labels."""
    return FEATURE_DISPLAY_LABELS.get(name, name.replace("_", " ").title())


def _safe_float(value: Any, default: float) -> float:
    """Convert optional/nullable values cleanly to float without NaN crashes."""
    if value is None:
        return default
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if np.isfinite(numeric) else default


def _sync_form_keys(applicant: dict[str, Any]) -> None:
    """Copy an applicant profile into Tab 1 form widget keys."""
    st.session_state["form_person_age"] = int(max(18, min(100, round(_safe_float(applicant.get("person_age"), 30)))))
    st.session_state["form_person_income"] = int(max(1_000, round(_safe_float(applicant.get("person_income"), 50_000))))
    st.session_state["form_person_emp_length"] = round(max(0.0, min(60.0, _safe_float(applicant.get("person_emp_length"), 3.0))), 1)
    st.session_state["form_cb_person_cred_hist_length"] = int(max(0, min(60, round(_safe_float(applicant.get("cb_person_cred_hist_length"), 4)))))
    st.session_state["form_loan_amnt"] = int(max(500, round(_safe_float(applicant.get("loan_amnt"), 10_000))))
    st.session_state["form_loan_int_rate"] = round(max(1.0, min(35.0, _safe_float(applicant.get("loan_int_rate"), 11.0))), 2)

    home = str(applicant.get("person_home_ownership", "RENT"))
    st.session_state["form_person_home_ownership"] = home if home in HOME_OWNERSHIP_OPTIONS else "RENT"

    intent = str(applicant.get("loan_intent", "PERSONAL"))
    st.session_state["form_loan_intent"] = intent if intent in LOAN_INTENT_OPTIONS else "PERSONAL"

    grade = str(applicant.get("loan_grade", "C"))
    st.session_state["form_loan_grade"] = grade if grade in LOAN_GRADE_ORDER else "C"

    default_flag = str(applicant.get("cb_person_default_on_file", "N"))
    st.session_state["form_cb_person_default_on_file"] = default_flag if default_flag in DEFAULT_ON_FILE_OPTIONS else "N"


def _sync_sim_keys(applicant: dict[str, Any]) -> None:
    """Copy an applicant profile into Tab 2 simulator widget keys with safe bounds."""
    base_loan = max(500, int(round(_safe_float(applicant.get("loan_amnt"), 10_000))))
    base_income = max(1_000, int(round(_safe_float(applicant.get("person_income"), 50_000))))
    base_rate = max(1.0, round(_safe_float(applicant.get("loan_int_rate"), 11.0), 2))
    grade = str(applicant.get("loan_grade", "C"))

    st.session_state["sim_loan_amnt"] = base_loan
    st.session_state["sim_person_income"] = base_income
    st.session_state["sim_loan_int_rate"] = base_rate
    st.session_state["sim_loan_grade"] = grade if grade in LOAN_GRADE_ORDER else "C"


def _init_session_state(demo_personas: dict[str, Any]) -> None:
    """Initialize canonical applicant state and widget keys on first page load."""
    if "active_applicant" not in st.session_state:
        default_persona = demo_personas.get("manual_review") or next(iter(demo_personas.values()))
        features = dict(default_persona["features"])
        st.session_state["active_applicant"] = features
        st.session_state["active_persona_label"] = "Manual Review Persona"
        _sync_form_keys(features)
        _sync_sim_keys(features)

    if "batch_df" not in st.session_state:
        st.session_state["batch_df"] = None
        st.session_state["batch_source_label"] = None
        st.session_state["batch_error"] = None
        st.session_state["last_upload_sig"] = None


def _apply_persona_callback(persona_key: str, label: str, demo_personas: dict[str, Any]) -> None:
    """Sidebar button callback to load a demo persona into both Tab 1 and Tab 2."""
    features = dict(demo_personas[persona_key]["features"])
    st.session_state["active_applicant"] = features
    st.session_state["active_persona_label"] = label
    _sync_form_keys(features)
    _sync_sim_keys(features)


def _render_decision_banner(decision: dict[str, Any], prefix: str = "") -> None:
    """Render a color-coded 3-tier underwriting decision badge and explanation."""
    tier = decision["decision_tier"]
    border_color, bg_color = TIER_COLORS.get(tier, (NAVY, "#EEF2F6"))
    label_prefix = f"{prefix}: " if prefix else ""
    st.markdown(
        f"""
        <div class="decision-banner" style="background-color:{bg_color}; border-left-color:{border_color};">
            <p class="decision-title" style="color:{border_color};">{label_prefix}{tier} ({decision['risk_band']})</p>
            <p class="decision-desc">{decision['description']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _build_risk_gauge(risk_score: float, low_cutoff: float, high_cutoff: float) -> go.Figure:
    """Build a 0-100% Plotly risk gauge shaded by the 3 underwriting tiers."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score * 100.0,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 34, "color": SLATE_TEXT}},
            title={"text": "Default Risk Ranking Score", "font": {"size": 15, "color": SLATE_MUTED}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": SLATE_MUTED},
                "bar": {"color": NAVY, "thickness": 0.28},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": GRID_COLOR,
                "steps": [
                    {"range": [0, low_cutoff * 100.0], "color": "#D1FAE5"},
                    {"range": [low_cutoff * 100.0, high_cutoff * 100.0], "color": "#FEF3C7"},
                    {"range": [high_cutoff * 100.0, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": RED, "width": 3},
                    "thickness": 0.85,
                    "value": high_cutoff * 100.0,
                },
            },
        )
    )
    fig.update_layout(
        height=265,
        margin={"l": 20, "r": 20, "t": 45, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": SLATE_TEXT},
    )
    return fig


def _build_local_shap_chart(contributions: list[dict[str, Any]], max_items: int = 10) -> go.Figure:
    """Plot grouped local SHAP log-odds contributions for one applicant."""
    top_items = [c for c in contributions if abs(float(c["shap_value"])) > 1e-6][:max_items]
    top_items = list(reversed(top_items))

    labels = [
        f"{_format_feature_label(item['feature'])} ({_format_raw_value(item['feature'], item['raw_value'])})"
        for item in top_items
    ]
    values = [float(item["shap_value"]) for item in top_items]
    colors = [RED if v > 0 else EMERALD for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": colors},
            text=[f"{v:+.3f}" for v in values],
            textposition="outside",
            hovertemplate="%{y}<br>SHAP (log-odds): %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.5, line_color=SLATE_MUTED)
    fig.update_layout(
        title={
            "text": "Local Grouped SHAP Contributions (log-odds vs. baseline)",
            "font": {"size": 15, "color": SLATE_TEXT},
        },
        xaxis={
            "title": {"text": "Contribution to Default Log-Odds (Red = Higher Risk, Green = Lower Risk)"},
            "gridcolor": GRID_COLOR,
            "zeroline": False,
        },
        yaxis={"title": {"text": ""}, "automargin": True},
        height=390,
        margin={"l": 10, "r": 55, "t": 48, "b": 45},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": SLATE_TEXT},
    )
    return fig


def _format_raw_value(feature: str, raw_val: Any) -> str:
    """Format a raw or engineered value cleanly for chart labels."""
    if raw_val is None:
        return "missing"
    if isinstance(raw_val, (int, float)):
        if feature in {"person_income", "loan_amnt"}:
            return f"${raw_val:,.0f}"
        if feature in {
            "loan_to_income_ratio",
            "annual_interest_burden",
            "emp_to_age_ratio",
            "cred_hist_to_age_ratio",
        }:
            return f"{raw_val * 100:.1f}%"
        if feature == "loan_int_rate":
            return f"{raw_val:.2f}%"
        return f"{raw_val:g}"
    return str(raw_val)


def _format_ratio_pct(val: Any) -> str:
    """Format an engineered ratio returned by explain_applicant() as a percentage."""
    if val is None or not isinstance(val, (int, float)) or not np.isfinite(val):
        return "N/A"
    return f"{val * 100:.1f}%"


def _build_tier_bar_chart(scored_df: pd.DataFrame) -> go.Figure:
    """Plot the batch tier breakdown bar chart."""
    tiers = [TIER_AUTO_APPROVE, TIER_MANUAL_REVIEW, TIER_AUTO_REJECT]
    counts = [int((scored_df["decision_tier"] == t).sum()) for t in tiers]
    colors = [EMERALD, AMBER, RED]

    fig = go.Figure(
        go.Bar(
            x=tiers,
            y=counts,
            marker={"color": colors},
            text=[f"{c} ({c / len(scored_df) * 100:.1f}%)" for c in counts],
            textposition="outside",
            hovertemplate="%{x}: %{y} applications<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": "Batch Decision Tier Breakdown", "font": {"size": 15, "color": SLATE_TEXT}},
        yaxis={"title": {"text": "Applications"}, "gridcolor": GRID_COLOR},
        xaxis={"title": {"text": ""}},
        height=310,
        margin={"l": 20, "r": 20, "t": 45, "b": 25},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": SLATE_TEXT},
    )
    return fig


def _build_cost_curve_chart(
    sweep_rows: list[dict[str, Any]],
    selected_row: dict[str, Any],
    live_opt_row: dict[str, Any],
    fn_cost: float,
    fp_cost: float,
) -> go.Figure:
    """Plot the live-recomputed banking cost curve across the OOF X_train sweep."""
    thresholds = [float(r["threshold"]) for r in sweep_rows]
    costs = [float(r["custom_cost"]) for r in sweep_rows]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=thresholds,
            y=costs,
            mode="lines+markers",
            name=f"Cost ({fn_cost:g}×FN + {fp_cost:g}×FP)",
            line={"color": NAVY, "width": 2.5},
            marker={"size": 7, "color": NAVY},
            hovertemplate="Threshold %{x:.2f}<br>Cost: %{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[float(live_opt_row["threshold"])],
            y=[float(live_opt_row["custom_cost"])],
            mode="markers",
            name=f"Live Optimal ({live_opt_row['threshold']:.2f})",
            marker={"size": 14, "color": EMERALD, "symbol": "diamond"},
            hovertemplate="Live Optimal: %{x:.2f}<br>Min Cost: %{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[float(selected_row["threshold"])],
            y=[float(selected_row["custom_cost"])],
            mode="markers",
            name=f"Selected ({selected_row['threshold']:.2f})",
            marker={"size": 13, "color": AMBER, "symbol": "circle-open", "line": {"width": 3}},
            hovertemplate="Selected: %{x:.2f}<br>Cost: %{y:,.0f}<extra></extra>",
        )
    )
    fig.add_vline(
        x=float(live_opt_row["threshold"]),
        line_dash="dash",
        line_color=EMERALD,
        line_width=1.5,
    )
    fig.update_layout(
        title={
            "text": "Illustrative Cost Curve (Out-of-Fold X_train Sweep — X_test Untouched)",
            "font": {"size": 14, "color": SLATE_TEXT},
        },
        xaxis={"title": {"text": "Decision Threshold"}, "gridcolor": GRID_COLOR, "dtick": 0.1},
        yaxis={"title": {"text": "Total Illustrative Cost"}, "gridcolor": GRID_COLOR},
        height=320,
        margin={"l": 20, "r": 20, "t": 45, "b": 40},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": SLATE_TEXT},
    )
    return fig


def _build_confusion_matrix_chart(row: dict[str, Any]) -> go.Figure:
    """Plot a 2x2 confusion matrix heatmap for the selected OOF threshold."""
    z = [[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]]
    labels = [
        [f"TN\n{row['tn']:,}", f"FP\n{row['fp']:,}"],
        [f"FN\n{row['fn']:,}", f"TP\n{row['tp']:,}"],
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Pred: Non-Default (0)", "Pred: Default (1)"],
            y=["Actual: Non-Default (0)", "Actual: Default (1)"],
            text=labels,
            texttemplate="%{text}",
            textfont={"size": 14},
            colorscale=[[0, "#EEF2F6"], [1, NAVY]],
            showscale=False,
            hovertemplate="%{y} | %{x}: %{z:,}<extra></extra>",
        )
    )
    fig.update_layout(
        title={
            "text": f"OOF Confusion Matrix at Threshold {row['threshold']:.2f}",
            "font": {"size": 14, "color": SLATE_TEXT},
        },
        yaxis={"autorange": "reversed"},
        height=320,
        margin={"l": 20, "r": 20, "t": 45, "b": 35},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": SLATE_TEXT},
    )
    return fig


def _build_roc_pr_curves(metrics: dict[str, Any]) -> tuple[go.Figure, go.Figure]:
    """Plot holdout X_test ROC and Precision-Recall curves from metrics.json."""
    roc = metrics["curves_test"]["roc"]
    pr = metrics["curves_test"]["pr"]
    winner = metrics["winning_model"]
    baseline_rate = float(metrics["split"]["test_default_rate"])

    roc_fig = go.Figure()
    roc_fig.add_trace(
        go.Scatter(
            x=roc["fpr"],
            y=roc["tpr"],
            mode="lines",
            name=f"{winner['name']} (AUC = {winner['test_roc_auc']:.4f})",
            line={"color": NAVY, "width": 2.5},
            hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
        )
    )
    roc_fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random (0.5000)",
            line={"color": GRID_COLOR, "dash": "dash"},
        )
    )
    roc_fig.update_layout(
        title={"text": "Holdout ROC Curve (X_test)", "font": {"size": 14, "color": SLATE_TEXT}},
        xaxis={"title": {"text": "False Positive Rate"}, "gridcolor": GRID_COLOR},
        yaxis={"title": {"text": "True Positive Rate"}, "gridcolor": GRID_COLOR},
        height=320,
        margin={"l": 20, "r": 20, "t": 45, "b": 35},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": SLATE_TEXT},
    )

    pr_fig = go.Figure()
    pr_fig.add_trace(
        go.Scatter(
            x=pr["recall"],
            y=pr["precision"],
            mode="lines",
            name=f"{winner['name']} (PR-AUC = {winner['test_pr_auc']:.4f})",
            line={"color": EMERALD, "width": 2.5},
            hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>",
        )
    )
    pr_fig.add_hline(
        y=baseline_rate,
        line_dash="dash",
        line_color=GRID_COLOR,
        annotation_text=f"Base rate ({baseline_rate * 100:.1f}%)",
        annotation_position="bottom right",
    )
    pr_fig.update_layout(
        title={"text": "Holdout Precision-Recall Curve (X_test)", "font": {"size": 14, "color": SLATE_TEXT}},
        xaxis={"title": {"text": "Recall (Default Class 1)"}, "gridcolor": GRID_COLOR},
        yaxis={"title": {"text": "Precision (Default Class 1)"}, "gridcolor": GRID_COLOR},
        height=320,
        margin={"l": 20, "r": 20, "t": 45, "b": 35},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": SLATE_TEXT},
    )
    return roc_fig, pr_fig


def _build_global_shap_chart(global_shap: list[dict[str, Any]], sample_size: int) -> go.Figure:
    """Plot grouped global SHAP importance (mean |SHAP|) from explain_summary.json."""
    items = list(reversed(global_shap[:12]))
    labels = [_format_feature_label(r["feature"]) for r in items]
    values = [float(r["mean_abs_shap"]) for r in items]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": NAVY},
            text=[f"{r['mean_abs_shap']:.3f} ({r['share_of_total_pct']:.1f}%)" for r in items],
            textposition="outside",
            hovertemplate="%{y}<br>Mean |SHAP|: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title={
            "text": f"Global Feature Importance — Mean |SHAP| (n={sample_size:,} stratified X_test)",
            "font": {"size": 14, "color": SLATE_TEXT},
        },
        xaxis={"title": {"text": "Mean |SHAP| (log-odds impact)"}, "gridcolor": GRID_COLOR},
        yaxis={"title": {"text": ""}, "automargin": True},
        height=390,
        margin={"l": 10, "r": 95, "t": 45, "b": 40},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": SLATE_TEXT},
    )
    return fig


def _build_fairness_chart(rows: list[dict[str, Any]], dim_label: str) -> go.Figure:
    """Plot subgroup rates alongside Disparate Impact Ratio with a 0.80 benchmark line."""
    segments = [f"{r['segment']}*" if r["small_sample_warning"] else str(r["segment"]) for r in rows]
    default_pct = [float(r["actual_default_rate"]) * 100.0 for r in rows]
    approve_pct = [float(r["auto_approve_rate"]) * 100.0 for r in rows]
    recall_pct = [
        float(r["default_recall_at_low_cutoff"]) * 100.0
        if r["default_recall_at_low_cutoff"] is not None
        else 0.0
        for r in rows
    ]
    di_ratios = [
        float(r["disparate_impact_ratio"]) if r["disparate_impact_ratio"] is not None else 0.0
        for r in rows
    ]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"{dim_label}: Default, Approve & Recall Rates (%)",
            f"{dim_label}: Disparate Impact Ratio (Ref = 1.00)",
        ),
        horizontal_spacing=0.10,
    )
    fig.add_trace(
        go.Bar(name="Actual Default %", x=segments, y=default_pct, marker_color=RED),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(name="Auto-Approve %", x=segments, y=approve_pct, marker_color=EMERALD),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(name="Default Recall@Low %", x=segments, y=recall_pct, marker_color=NAVY),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="DI Ratio",
            x=segments,
            y=di_ratios,
            marker_color=[AMBER if v < 0.80 else NAVY for v in di_ratios],
            text=[f"{v:.2f}" for v in di_ratios],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_hline(
        y=0.80,
        line_dash="dash",
        line_color=RED,
        annotation_text="0.80 benchmark",
        annotation_position="top right",
        row=1,
        col=2,
    )
    fig.update_yaxes(title_text="%", gridcolor=GRID_COLOR, row=1, col=1)
    fig.update_yaxes(
        title_text="Ratio vs. Ref (n >= 100)",
        range=[0, max(1.18, max(di_ratios, default=1.0) + 0.15)],
        gridcolor=GRID_COLOR,
        row=1,
        col=2,
    )
    fig.update_layout(
        barmode="group",
        height=370,
        margin={"l": 20, "r": 20, "t": 55, "b": 35},
        legend={"orientation": "h", "yanchor": "top", "y": -0.14, "x": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": SLATE_TEXT},
    )
    return fig


def _render_sidebar(
    metrics: dict[str, Any],
    demo_personas: dict[str, Any],
    low_cutoff: float,
    high_cutoff: float,
) -> None:
    """Render sidebar preset personas, routing cutoffs, and live model metadata."""
    winner = metrics["winning_model"]
    with st.sidebar:
        st.markdown("### Demo Applicant Personas")
        st.caption("Pre-populate Single Underwriter & What-If Simulator from holdout profiles:")
        persona_buttons = [
            ("auto_approve", "Auto-Approve Persona"),
            ("manual_review", "Manual Review Persona"),
            ("auto_reject", "Auto-Reject Persona"),
        ]
        for key, label in persona_buttons:
            if key in demo_personas:
                score_pct = float(demo_personas[key]["risk_score"]) * 100.0
                st.button(
                    f"{label} ({score_pct:.1f}%)",
                    key=f"btn_persona_{key}",
                    width="stretch",
                    on_click=_apply_persona_callback,
                    args=(key, label, demo_personas),
                )

        st.divider()
        st.markdown("### Active Routing Cutoffs")
        st.markdown(
            f"""
            <div class="sidebar-meta">
                <strong style="color:{EMERALD};">Auto-Approve:</strong> &lt; {low_cutoff:.2f} ({low_cutoff * 100:.0f}%)<br/>
                <strong style="color:{AMBER};">Manual Review:</strong> {low_cutoff:.2f} – &lt; {high_cutoff:.2f}<br/>
                <strong style="color:{RED};">Auto-Reject:</strong> &ge; {high_cutoff:.2f} ({high_cutoff * 100:.0f}%)
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Champion Model Metadata")
        st.markdown(
            f"""
            <div class="sidebar-meta">
                <strong>Model:</strong> {winner['name']}<br/>
                <strong>CV ROC-AUC:</strong> {winner['cv_roc_auc_mean']:.4f} &plusmn; {winner['cv_roc_auc_std']:.4f}<br/>
                <strong>Test ROC-AUC:</strong> {winner['test_roc_auc']:.4f}<br/>
                <strong>Test PR-AUC:</strong> {winner['test_pr_auc']:.4f}<br/>
                <strong>Cost Opt. Cutoff:</strong> {winner['optimal_threshold']:.2f}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"Active profile: **{st.session_state.get('active_persona_label', 'Custom')}**")


def _render_tab_underwriter(
    pipeline: Any, low_cutoff: float, high_cutoff: float
) -> None:
    """Tab 1: Single Applicant Underwriter form, gauge, ratios, and local SHAP."""
    st.subheader("Single Applicant Underwriter")
    st.caption(
        "Enter the 10 raw applicant attributes below. Pre-rounded `loan_percent_income` "
        "is intentionally excluded — domain ratios are computed safely inside the model pipeline."
    )

    with st.form("underwriter_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Borrower Profile**")
            person_age = st.number_input(
                "Applicant Age (years)",
                min_value=18,
                max_value=100,
                step=1,
                key="form_person_age",
            )
            person_home_ownership = st.selectbox(
                "Home Ownership",
                options=HOME_OWNERSHIP_OPTIONS,
                key="form_person_home_ownership",
            )
            person_emp_length = st.number_input(
                "Employment Length (years)",
                min_value=0.0,
                max_value=60.0,
                step=0.5,
                key="form_person_emp_length",
            )
            cb_person_cred_hist_length = st.number_input(
                "Credit History Length (years)",
                min_value=0,
                max_value=60,
                step=1,
                key="form_cb_person_cred_hist_length",
            )

        with col2:
            st.markdown("**Income & Credit History**")
            person_income = st.number_input(
                "Annual Income ($)",
                min_value=1_000,
                max_value=10_000_000,
                step=1_000,
                key="form_person_income",
            )
            cb_person_default_on_file = st.selectbox(
                "Prior Default on File",
                options=DEFAULT_ON_FILE_OPTIONS,
                format_func=lambda x: "Yes (Y)" if x == "Y" else "No (N)",
                key="form_cb_person_default_on_file",
            )
            loan_grade = st.selectbox(
                "Loan Grade (A = Lowest Risk, G = Highest)",
                options=LOAN_GRADE_ORDER,
                key="form_loan_grade",
            )

        with col3:
            st.markdown("**Loan Request**")
            loan_intent = st.selectbox(
                "Loan Purpose",
                options=LOAN_INTENT_OPTIONS,
                key="form_loan_intent",
            )
            loan_amnt = st.number_input(
                "Loan Amount ($)",
                min_value=500,
                max_value=100_000,
                step=250,
                key="form_loan_amnt",
            )
            loan_int_rate = st.number_input(
                "Interest Rate (%)",
                min_value=1.0,
                max_value=35.0,
                step=0.25,
                key="form_loan_int_rate",
            )

        submitted = st.form_submit_button(
            "Evaluate Application", type="primary", width="stretch"
        )

    if submitted:
        updated_applicant = {
            "person_age": int(person_age),
            "person_income": int(person_income),
            "person_home_ownership": str(person_home_ownership),
            "person_emp_length": float(person_emp_length),
            "loan_intent": str(loan_intent),
            "loan_grade": str(loan_grade),
            "loan_amnt": int(loan_amnt),
            "loan_int_rate": float(loan_int_rate),
            "cb_person_default_on_file": str(cb_person_default_on_file),
            "cb_person_cred_hist_length": int(cb_person_cred_hist_length),
        }
        st.session_state["active_applicant"] = updated_applicant
        st.session_state["active_persona_label"] = "Custom Form Submission"
        _sync_sim_keys(updated_applicant)

    active_applicant = st.session_state["active_applicant"]
    applicant_df = pd.DataFrame([active_applicant])
    explanation = explain_applicant(
        applicant_df,
        pipeline,
        top_n=8,
        low_cutoff=low_cutoff,
        high_cutoff=high_cutoff,
    )
    decision = route_decision(
        explanation["risk_score"], low_cutoff=low_cutoff, high_cutoff=high_cutoff
    )

    st.divider()
    gauge_col, summary_col = st.columns([1.05, 1.35])
    with gauge_col:
        st.plotly_chart(
            _build_risk_gauge(explanation["risk_score"], low_cutoff, high_cutoff),
            width="stretch",
        )
    with summary_col:
        _render_decision_banner(decision)
        # Pull engineered ratios straight from explain_applicant() so app.py does zero math.
        contrib_raw_map = {
            item["feature"]: item["raw_value"] for item in explanation["contributions"]
        }
        m1, m2 = st.columns(2)
        m1.metric(
            "Loan-to-Income Ratio",
            _format_ratio_pct(contrib_raw_map.get("loan_to_income_ratio")),
            help="Loan amount divided by gross annual income.",
        )
        m2.metric(
            "Annual Interest Burden",
            _format_ratio_pct(contrib_raw_map.get("annual_interest_burden")),
            help="Estimated first-year interest cost as a share of income.",
        )
        m3, m4 = st.columns(2)
        m3.metric(
            "Employment / Age",
            _format_ratio_pct(contrib_raw_map.get("emp_to_age_ratio")),
            help="Employment length relative to applicant age.",
        )
        m4.metric(
            "Credit History / Age",
            _format_ratio_pct(contrib_raw_map.get("cred_hist_to_age_ratio")),
            help="Credit bureau file age relative to applicant age.",
        )
        st.caption(
            f"Base model log-odds: `{explanation['base_value']:.4f}` · "
            f"Explainer: `{explanation['explainer_method']}` · "
            "One-hot dummy features grouped into parent categories."
        )

    st.plotly_chart(
        _build_local_shap_chart(explanation["contributions"], max_items=10),
        width="stretch",
    )


def _render_tab_what_if(
    pipeline: Any, low_cutoff: float, high_cutoff: float
) -> None:
    """Tab 2: Live interactive What-If simulator and top-3 recommendations."""
    st.subheader("Interactive What-If Simulator")
    active = dict(st.session_state["active_applicant"])

    # Derive dynamic slider bounds strictly from active_applicant (never from sim_* state).
    base_loan = max(500, int(round(_safe_float(active.get("loan_amnt"), 10_000))))
    base_income = max(1_000, int(round(_safe_float(active.get("person_income"), 50_000))))
    raw_rate = active.get("loan_int_rate")
    rate_missing = raw_rate is None or pd.isna(raw_rate)
    base_rate = 11.0 if rate_missing else max(1.0, round(float(raw_rate), 2))
    base_grade = str(active.get("loan_grade", "C"))
    if base_grade not in LOAN_GRADE_ORDER:
        base_grade = "C"

    loan_max = max(50_000, int(base_loan * 1.5))
    income_max = max(250_000, int(base_income * 1.5))
    rate_max = max(25.0, round(base_rate + 5.0, 2))

    # Clamp stored sim_* values cleanly within the active_applicant-derived bounds.
    st.session_state["sim_loan_amnt"] = int(
        max(500, min(loan_max, round(_safe_float(st.session_state.get("sim_loan_amnt"), base_loan))))
    )
    st.session_state["sim_person_income"] = int(
        max(1_000, min(income_max, round(_safe_float(st.session_state.get("sim_person_income"), base_income))))
    )
    st.session_state["sim_loan_int_rate"] = round(
        max(1.0, min(rate_max, _safe_float(st.session_state.get("sim_loan_int_rate"), base_rate))), 2
    )
    if st.session_state.get("sim_loan_grade") not in LOAN_GRADE_ORDER:
        st.session_state["sim_loan_grade"] = base_grade

    st.caption(
        f"Adjust terms live relative to **{st.session_state.get('active_persona_label', 'Active Applicant')}** "
        f"(baseline: `${base_loan:,}` loan, `{base_rate:.2f}%` rate, `${base_income:,}` income, grade `{base_grade}`)."
    )
    if rate_missing:
        st.caption("Interest rate was missing on the active profile; simulator defaulted to `11.00%`.")

    c1, c2 = st.columns(2)
    with c1:
        sim_loan = st.slider(
            "Loan Amount ($)",
            min_value=500,
            max_value=loan_max,
            step=250,
            key="sim_loan_amnt",
        )
        sim_rate = st.slider(
            "Interest Rate (%)",
            min_value=1.0,
            max_value=rate_max,
            step=0.25,
            key="sim_loan_int_rate",
        )
    with c2:
        sim_income = st.slider(
            "Annual Income ($)",
            min_value=1_000,
            max_value=income_max,
            step=1_000,
            key="sim_person_income",
        )
        sim_grade = st.select_slider(
            "Loan Grade (A = Strongest, G = Riskiest)",
            options=LOAN_GRADE_ORDER,
            key="sim_loan_grade",
        )

    baseline_score = float(predict_risk_score(pd.DataFrame([active]), pipeline)[0])
    baseline_decision = route_decision(baseline_score, low_cutoff=low_cutoff, high_cutoff=high_cutoff)

    simulated = dict(active)
    simulated["loan_amnt"] = int(sim_loan)
    simulated["loan_int_rate"] = float(sim_rate)
    simulated["person_income"] = int(sim_income)
    simulated["loan_grade"] = str(sim_grade)
    sim_score = float(predict_risk_score(pd.DataFrame([simulated]), pipeline)[0])
    sim_decision = route_decision(sim_score, low_cutoff=low_cutoff, high_cutoff=high_cutoff)
    delta_pp = (sim_score - baseline_score) * 100.0

    tier_rank = {TIER_AUTO_APPROVE: 0, TIER_MANUAL_REVIEW: 1, TIER_AUTO_REJECT: 2}
    tier_improved = tier_rank[sim_decision["decision_tier"]] < tier_rank[baseline_decision["decision_tier"]]

    b_col, s_col = st.columns(2)
    with b_col:
        st.metric("Baseline Risk Score", f"{baseline_score * 100:.2f}%")
        _render_decision_banner(baseline_decision, prefix="Baseline")
    with s_col:
        st.metric(
            "Simulated Risk Score",
            f"{sim_score * 100:.2f}%",
            delta=f"{delta_pp:+.2f} pp",
            delta_color="inverse",
        )
        _render_decision_banner(sim_decision, prefix="Simulated")

    if tier_improved:
        st.success(
            f"Decision tier improved from **{baseline_decision['decision_tier']}** "
            f"to **{sim_decision['decision_tier']}**."
        )

    st.divider()
    st.markdown("#### Top 3 Actionable Single-Variable Recommendations")
    suggestions = generate_what_if_suggestions(
        active, pipeline, low_cutoff=low_cutoff, high_cutoff=high_cutoff
    )
    if baseline_decision["decision_tier"] == TIER_AUTO_APPROVE:
        st.success(
            "This baseline applicant is already in the **Auto-Approve** tier "
            f"(score `< {low_cutoff * 100:.0f}%`). No risk-reduction adjustment is required."
        )
    elif not suggestions:
        st.info("No single-variable adjustment reduced this applicant's risk score further.")
    else:
        cols = st.columns(len(suggestions))
        for col, item in zip(cols, suggestions):
            with col:
                st.metric(
                    label=item["scenario"],
                    value=f"{item['new_risk_score'] * 100:.2f}%",
                    delta=f"{item['risk_delta'] * 100:+.2f} pp",
                    delta_color="inverse",
                )
                badge_note = " *(Tier improved)*" if item["tier_improved"] else ""
                st.caption(f"Resulting tier: **{item['new_decision_tier']}**{badge_note}")


def _render_tab_batch(
    pipeline: Any, low_cutoff: float, high_cutoff: float
) -> None:
    """Tab 3: Batch CSV upload, validation, scoring, KPI summary, and export."""
    st.subheader("Batch CSV Underwriting")
    st.caption(
        "Upload a portfolio CSV to score applications at once. Extra columns such as "
        "`loan_percent_income` or `loan_status` are ignored safely during scoring."
    )

    up_col, btn_col = st.columns([2.2, 1.0])
    with up_col:
        uploaded_file = st.file_uploader(
            "Upload applicant CSV",
            type=["csv"],
            key="batch_csv_uploader",
        )
    with btn_col:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        load_sample_clicked = st.button(
            "Load Sample Batch (30 rows)",
            key="btn_load_sample_batch",
            width="stretch",
        )

    # Track source precedence via (name, size) so new uploads and sample button both override cleanly.
    if uploaded_file is None:
        st.session_state["last_upload_sig"] = None
    else:
        upload_sig = (uploaded_file.name, int(uploaded_file.size))
        if upload_sig != st.session_state.get("last_upload_sig"):
            st.session_state["last_upload_sig"] = upload_sig
            try:
                uploaded_df = pd.read_csv(uploaded_file)
                if uploaded_df.empty:
                    st.session_state["batch_df"] = None
                    st.session_state["batch_source_label"] = None
                    st.session_state["batch_error"] = (
                        f"Uploaded file `{uploaded_file.name}` contains 0 rows."
                    )
                else:
                    st.session_state["batch_df"] = uploaded_df
                    st.session_state["batch_source_label"] = (
                        f"Uploaded CSV: {uploaded_file.name} ({len(uploaded_df):,} rows)"
                    )
                    st.session_state["batch_error"] = None
            except (pd.errors.EmptyDataError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
                st.session_state["batch_df"] = None
                st.session_state["batch_source_label"] = None
                st.session_state["batch_error"] = (
                    f"Could not parse `{uploaded_file.name}` as a valid UTF-8 CSV: {exc}"
                )

    if load_sample_clicked:
        sample_df = _get_sample_batch().copy()
        st.session_state["batch_df"] = sample_df
        st.session_state["batch_source_label"] = (
            f"Sample Batch: data/sample_batch.csv ({len(sample_df):,} rows)"
        )
        st.session_state["batch_error"] = None

    if st.session_state.get("batch_error"):
        st.error(st.session_state["batch_error"])
        return

    raw_batch = st.session_state.get("batch_df")
    if raw_batch is None:
        st.info("Upload a CSV above or click **Load Sample Batch (30 rows)** to score applications.")
        return

    try:
        scored_df = score_batch(
            raw_batch, pipeline, low_cutoff=low_cutoff, high_cutoff=high_cutoff
        )
    except ValueError as exc:
        st.error(f"Batch validation failed: {exc}")
        return

    st.caption(f"Currently scored source: **{st.session_state['batch_source_label']}**")

    total = len(scored_df)
    approve_pct = (scored_df["decision_tier"] == TIER_AUTO_APPROVE).mean() * 100.0
    review_pct = (scored_df["decision_tier"] == TIER_MANUAL_REVIEW).mean() * 100.0
    reject_pct = (scored_df["decision_tier"] == TIER_AUTO_REJECT).mean() * 100.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Applications", f"{total:,}")
    k2.metric("Auto-Approve %", f"{approve_pct:.1f}%")
    k3.metric("Manual Review %", f"{review_pct:.1f}%")
    k4.metric("Auto-Reject %", f"{reject_pct:.1f}%")

    scored_sorted = scored_df.sort_values("default_risk_score", ascending=False).reset_index(drop=True)
    st.plotly_chart(_build_tier_bar_chart(scored_sorted), width="stretch")

    column_config: dict[str, Any] = {
        "default_risk_score": st.column_config.NumberColumn(
            "Default Risk Score", format="%.4f"
        ),
        "decision_tier": st.column_config.TextColumn("Decision Tier"),
    }
    if "person_income" in scored_sorted.columns:
        column_config["person_income"] = st.column_config.NumberColumn(
            "Annual Income ($)", format="$%d"
        )
    if "loan_amnt" in scored_sorted.columns:
        column_config["loan_amnt"] = st.column_config.NumberColumn(
            "Loan Amount ($)", format="$%d"
        )
    if "loan_int_rate" in scored_sorted.columns:
        column_config["loan_int_rate"] = st.column_config.NumberColumn(
            "Interest Rate (%)", format="%.2f%%"
        )

    st.dataframe(
        scored_sorted,
        width="stretch",
        hide_index=True,
        column_config=column_config,
    )

    csv_bytes = scored_sorted.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Scored CSV",
        data=csv_bytes,
        file_name="scored_loan_applications.csv",
        mime="text/csv",
        type="primary",
        width="stretch",
    )


def _render_tab_model_card(
    metrics: dict[str, Any],
    explain_summary: dict[str, Any],
    low_cutoff: float,
) -> None:
    """Tab 4: Model card, audit stats, interactive Threshold Lab, curves, and fairness."""
    audit = metrics["audit_stats"]
    winner = metrics["winning_model"]
    split = metrics["split"]

    st.subheader("Data Cleaning Audit & 4-Model Benchmark")
    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric("Raw Rows", f"{audit['raw_rows']:,}")
    a2.metric("Duplicates Removed", f"{audit['duplicates_removed']:,}")
    a3.metric("Anomalies Removed", f"{audit['anomalies_removed']:,}")
    a4.metric("Clean Rows", f"{audit['final_rows']:,}")
    a5.metric("Default Rate", f"{audit['default_rate_pct']:.2f}%")
    st.caption(
        f"Split: `{split['train_rows']:,}` train / `{split['test_rows']:,}` holdout test "
        f"(stratified, `random_state={split['random_state']}`). "
        f"Dropped redundant columns: `{', '.join(audit.get('dropped_columns', [])) or 'none'}`."
    )

    bench_rows = []
    for row in metrics["benchmark"]:
        is_winner = row["model_name"] == winner["name"]
        bench_rows.append(
            {
                "Model": f"{row['model_name']} ★" if is_winner else row["model_name"],
                "CV Strategy": row["cv_strategy"],
                "CV ROC-AUC": f"{row['cv_roc_auc_mean']:.4f} ± {row['cv_roc_auc_std']:.4f}",
                "Test ROC-AUC": round(float(row["test_roc_auc"]), 4),
                "Test PR-AUC": round(float(row["test_pr_auc"]), 4),
                "Precision (1)": round(float(row["test_precision"]), 4),
                "Recall (1)": round(float(row["test_recall"]), 4),
                "F1 (1)": round(float(row["test_f1"]), 4),
                "Accuracy": round(float(row["test_accuracy"]), 4),
            }
        )
    st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Interactive Threshold Lab")
    st.caption(
        "**Out-of-fold X_train sweep — X_test untouched.** Adjust illustrative "
        "`FN Cost` and `FP Cost` to recompute total banking cost and find the live "
        "cost-minimizing threshold."
    )

    t_col1, t_col2, t_col3 = st.columns([1.6, 1.0, 1.0])
    with t_col1:
        selected_threshold = st.slider(
            "Inspect Decision Threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(low_cutoff),
            step=0.05,
            key="lab_threshold_slider",
        )
    with t_col2:
        fn_cost = st.number_input(
            "FN Cost (Missed Default)",
            min_value=1,
            max_value=100,
            value=int(metrics["cost_assumptions"]["fn_cost"]),
            step=1,
            key="lab_fn_cost",
        )
    with t_col3:
        fp_cost = st.number_input(
            "FP Cost (Declined Safe Loan)",
            min_value=1,
            max_value=100,
            value=int(metrics["cost_assumptions"]["fp_cost"]),
            step=1,
            key="lab_fp_cost",
        )

    sweep_raw = metrics["threshold_sweep_oof_train"]
    recomputed_sweep = [
        {**row, "custom_cost": int(fn_cost) * int(row["fn"]) + int(fp_cost) * int(row["fp"])}
        for row in sweep_raw
    ]
    # Nearest-match avoids floating-point equality misses (e.g., 0.30000000000000004).
    selected_row = min(
        recomputed_sweep, key=lambda r: abs(float(r["threshold"]) - float(selected_threshold))
    )
    live_opt_row = min(
        recomputed_sweep, key=lambda r: (r["custom_cost"], -r["recall"], -r["f1"])
    )

    lm1, lm2, lm3, lm4, lm5, lm6 = st.columns(6)
    lm1.metric("Precision", f"{selected_row['precision']:.3f}")
    lm2.metric("Recall", f"{selected_row['recall']:.3f}")
    lm3.metric("F1-Score", f"{selected_row['f1']:.3f}")
    lm4.metric("FN / FP", f"{selected_row['fn']:,} / {selected_row['fp']:,}")
    lm5.metric("Selected Cost", f"{selected_row['custom_cost']:,}")
    lm6.metric(
        "Live Optimal Cutoff",
        f"{live_opt_row['threshold']:.2f}",
        delta=f"Min cost {live_opt_row['custom_cost']:,}",
        delta_color="off",
    )

    c_curve, c_cm = st.columns([1.35, 1.0])
    with c_curve:
        st.plotly_chart(
            _build_cost_curve_chart(
                recomputed_sweep, selected_row, live_opt_row, float(fn_cost), float(fp_cost)
            ),
            width="stretch",
        )
    with c_cm:
        st.plotly_chart(_build_confusion_matrix_chart(selected_row), width="stretch")

    st.caption(
        f"Note: Live optimal cutoff (`{live_opt_row['threshold']:.2f}`) updates dynamically "
        f"for `{fn_cost}×FN + {fp_cost}×FP`. Active routing in Tabs 1–3 remains anchored "
        f"to the saved model cutoff (`{low_cutoff:.2f}`)."
    )

    st.divider()
    st.subheader("Evaluation Curves & Global SHAP Importance")
    roc_fig, pr_fig = _build_roc_pr_curves(metrics)
    r_col, p_col = st.columns(2)
    with r_col:
        st.plotly_chart(roc_fig, width="stretch")
    with p_col:
        st.plotly_chart(pr_fig, width="stretch")

    st.plotly_chart(
        _build_global_shap_chart(
            explain_summary["global_shap"], int(explain_summary["global_shap_sample_size"])
        ),
        width="stretch",
    )

    st.divider()
    st.subheader("Segment & Fairness Audit (Holdout X_test)")
    dim_options = {
        "Age Group": "age_group",
        "Home Ownership": "person_home_ownership",
        "Loan Intent": "loan_intent",
    }
    selected_dim_label = st.selectbox(
        "Select Segment Dimension",
        options=list(dim_options.keys()),
        key="fairness_dim_select",
    )
    dim_key = dim_options[selected_dim_label]
    seg_audit = explain_summary["segment_audit"]
    seg_rows = seg_audit[dim_key]
    ref_seg = seg_audit["reference_segments"][dim_key]
    min_ref = int(seg_audit["min_reference_segment_size"])

    table_rows = [
        {
            "Segment": f"{r['segment']} *" if r["small_sample_warning"] else r["segment"],
            "Count": int(r["count"]),
            "Actual Default %": round(float(r["actual_default_rate"]) * 100.0, 2),
            "Auto-Approve %": round(float(r["auto_approve_rate"]) * 100.0, 2),
            "Manual Review %": round(float(r["manual_review_rate"]) * 100.0, 2),
            "Auto-Reject %": round(float(r["auto_reject_rate"]) * 100.0, 2),
            "Default Recall@Low %": (
                round(float(r["default_recall_at_low_cutoff"]) * 100.0, 2)
                if r["default_recall_at_low_cutoff"] is not None
                else None
            ),
            "Disparate Impact Ratio": r["disparate_impact_ratio"],
        }
        for r in seg_rows
    ]
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)
    st.plotly_chart(_build_fairness_chart(seg_rows, selected_dim_label), width="stretch")

    small_buckets = [
        f"`{r['segment']}` (n={r['count']})" for r in seg_rows if r["small_sample_warning"]
    ]
    ref_note = (
        f"Disparate Impact Ratio denominator uses `{ref_seg}` (highest auto-approve rate "
        f"among segments with `count >= {min_ref}`). "
    )
    if small_buckets:
        ref_note += (
            f"*Small-sample warning:* {', '.join(small_buckets)} excluded from the reference "
            "denominator due to high sampling variance. "
        )
    ref_note += (
        "Approval-rate differences across risk-bearing segments (e.g., `RENT` vs. `OWN`) "
        "should be interpreted alongside underlying actual default rates."
    )
    st.caption(ref_note)


def main() -> None:
    """Render the complete 4-tab Loan Risk & Underwriting Engine app."""
    pipeline = _get_pipeline()
    metrics = _get_metrics()
    explain_summary = _get_explain_summary()
    low_cutoff, high_cutoff = get_default_cutoffs(metrics)
    demo_personas = explain_summary["demo_personas"]

    _init_session_state(demo_personas)
    _render_sidebar(metrics, demo_personas, low_cutoff, high_cutoff)

    st.title("Loan Risk & Underwriting Engine")
    st.caption(
        f"Powered by **{metrics['winning_model']['name']}** · Outputs are "
        "**Default Risk Ranking Scores** (uncalibrated due to `scale_pos_weight`), "
        f"with borderline cases (`{low_cutoff:.2f} – < {high_cutoff:.2f}`) routed to human underwriters."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Single Applicant Underwriter",
            "What-If Simulator",
            "Batch CSV Underwriting",
            "Model Card, Threshold Lab & Fairness",
        ]
    )
    with tab1:
        _render_tab_underwriter(pipeline, low_cutoff, high_cutoff)
    with tab2:
        _render_tab_what_if(pipeline, low_cutoff, high_cutoff)
    with tab3:
        _render_tab_batch(pipeline, low_cutoff, high_cutoff)
    with tab4:
        _render_tab_model_card(metrics, explain_summary, low_cutoff)

    st.markdown(
        """
        <div class="footer-note">
            <strong>Portfolio Disclaimer:</strong> Trained on the public Kaggle credit dataset
            (<code>laotse/credit-risk-dataset</code>). Predictions represent uncalibrated default risk
            ranking scores for demonstration only — not live credit decisions or legal/financial advice.
            Borderline risk tiers are escalated for human-in-the-loop underwriting review.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
