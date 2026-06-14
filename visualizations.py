"""Interactive Plotly visualizations for SIA."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config import CONFIG


PLOTLY_TEMPLATE = "plotly_dark"


def priority_distribution(df: pd.DataFrame) -> go.Figure:
    """Assigned priority distribution."""

    column = "assigned_priority_normalized"
    fig = px.histogram(df, x=column, color=column, template=PLOTLY_TEMPLATE)
    fig.update_layout(title="Assigned Priority Distribution", showlegend=False)
    return fig


def predicted_severity_distribution(df: pd.DataFrame) -> go.Figure:
    """Predicted severity distribution."""

    fig = px.histogram(df, x="predicted_severity", color="predicted_severity", template=PLOTLY_TEMPLATE)
    fig.update_layout(title="Predicted Severity Distribution", showlegend=False)
    return fig


def mismatch_distribution(df: pd.DataFrame) -> go.Figure:
    """Mismatch type distribution."""

    fig = px.histogram(df, x="mismatch_type", color="mismatch_type", template=PLOTLY_TEMPLATE)
    fig.update_layout(title="Priority Mismatch Distribution", showlegend=False)
    return fig


def channel_analysis(df: pd.DataFrame) -> go.Figure:
    """Mismatch rate by channel."""

    column = CONFIG.text_columns.channel
    grouped = df.groupby(column, dropna=False)["priority_mismatch"].mean().reset_index()
    grouped["mismatch_rate"] = grouped["priority_mismatch"] * 100
    fig = px.bar(grouped, x=column, y="mismatch_rate", template=PLOTLY_TEMPLATE)
    fig.update_layout(title="Mismatch Rate by Channel", yaxis_title="Mismatch Rate (%)")
    return fig


def customer_tier_analysis(df: pd.DataFrame) -> go.Figure:
    """Mismatch rate by customer tier."""

    column = CONFIG.text_columns.customer_tier
    grouped = df.groupby(column, dropna=False)["priority_mismatch"].mean().reset_index()
    grouped["mismatch_rate"] = grouped["priority_mismatch"] * 100
    fig = px.bar(grouped, x=column, y="mismatch_rate", template=PLOTLY_TEMPLATE)
    fig.update_layout(title="Mismatch Rate by Customer Tier", yaxis_title="Mismatch Rate (%)")
    return fig


def ticket_type_analysis(df: pd.DataFrame) -> go.Figure:
    """Mismatch rate by ticket type."""

    column = CONFIG.text_columns.ticket_type
    grouped = df.groupby(column, dropna=False)["priority_mismatch"].mean().reset_index()
    grouped["mismatch_rate"] = grouped["priority_mismatch"] * 100
    fig = px.bar(grouped, x=column, y="mismatch_rate", template=PLOTLY_TEMPLATE)
    fig.update_layout(title="Mismatch Rate by Ticket Type", yaxis_title="Mismatch Rate (%)")
    return fig


def resolution_time_histogram(df: pd.DataFrame) -> go.Figure:
    """Resolution time histogram."""

    fig = px.histogram(
        df,
        x=CONFIG.text_columns.resolution_time,
        color="priority_mismatch",
        nbins=40,
        template=PLOTLY_TEMPLATE,
    )
    fig.update_layout(title="Resolution Time Histogram")
    return fig


def confusion_matrix_figure(matrix: list[list[int]] | np.ndarray) -> go.Figure:
    """Confusion matrix heatmap."""

    array = np.asarray(matrix)
    fig = px.imshow(
        array,
        text_auto=True,
        labels={"x": "Predicted", "y": "Actual", "color": "Count"},
        x=["Consistent", "Mismatch"],
        y=["Consistent", "Mismatch"],
        template=PLOTLY_TEMPLATE,
    )
    fig.update_layout(title="Confusion Matrix")
    return fig


def roc_curve_figure(curves: dict[str, list[float]]) -> go.Figure:
    """ROC curve figure."""

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curves["roc_fpr"], y=curves["roc_tpr"], mode="lines", name="ROC"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line={"dash": "dash"}))
    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template=PLOTLY_TEMPLATE,
    )
    return fig


def precision_recall_curve_figure(curves: dict[str, list[float]]) -> go.Figure:
    """Precision-recall curve figure."""

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=curves["recall"], y=curves["precision"], mode="lines", name="PR")
    )
    fig.update_layout(
        title="Precision Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        template=PLOTLY_TEMPLATE,
    )
    return fig


def feature_importance_figure(importance: pd.DataFrame, top_n: int = 25) -> go.Figure:
    """Feature importance bar chart."""

    plot_df = importance.head(top_n).sort_values("mean_abs_shap")
    fig = px.bar(
        plot_df,
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        template=PLOTLY_TEMPLATE,
    )
    fig.update_layout(title="SHAP Feature Importance", yaxis_title="")
    return fig


def shap_summary_figure(importance: pd.DataFrame, top_n: int = 25) -> go.Figure:
    """Plotly-compatible SHAP summary approximation."""

    return feature_importance_figure(importance, top_n=top_n)


def dashboard_figures(df: pd.DataFrame) -> dict[str, Any]:
    """Create standard dashboard figures."""

    return {
        "priority_distribution": priority_distribution(df),
        "predicted_severity_distribution": predicted_severity_distribution(df),
        "mismatch_distribution": mismatch_distribution(df),
        "channel_analysis": channel_analysis(df),
        "customer_tier_analysis": customer_tier_analysis(df),
        "ticket_type_analysis": ticket_type_analysis(df),
        "resolution_time_histogram": resolution_time_histogram(df),
    }

