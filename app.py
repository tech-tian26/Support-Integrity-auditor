"""Streamlit application for Support Integrity Auditor."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from adversarial_testing import create_adversarial_tickets
from config import (
    ADVERSARIAL_RESULTS_PATH,
    CONFIG,
    DOSSIERS_PATH,
    METRICS_REPORT_PATH,
    PREDICTIONS_PATH,
    PROCESSED_DATA_PATH,
    PSEUDO_LABELS_PATH,
    SHAP_GLOBAL_PATH,
    initialize_runtime,
)
from dossier_generator import generate_dossier
from explainability import explain_single_prediction
from feature_engineering import engineer_features
from model import build_inference_matrix, load_model_artifacts
from predict import predict_dataframe
from preprocessing import preprocess_dataframe
from pseudo_labeling import generate_pseudo_labels, load_embedding_model
from utils import get_binary_probabilities, load_json, read_csv
from visualizations import (
    channel_analysis,
    confusion_matrix_figure,
    customer_tier_analysis,
    dashboard_figures,
    feature_importance_figure,
    precision_recall_curve_figure,
    priority_distribution,
    resolution_time_histogram,
    roc_curve_figure,
    ticket_type_analysis,
)


initialize_runtime()


st.set_page_config(
    page_title=CONFIG.app.page_title,
    page_icon=CONFIG.app.page_icon,
    layout=CONFIG.app.layout,
)


st.markdown(
    """
    <style>
    .stApp { background: #0e1117; color: #f5f7fb; }
    [data-testid="stMetricValue"] { color: #7dd3fc; }
    [data-testid="stSidebar"] { background: #111827; }
    .sia-card {
        border: 1px solid #263244;
        border-radius: 8px;
        padding: 1rem;
        background: #151b25;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_table(path: str) -> pd.DataFrame:
    """Load a CSV table if it exists."""

    csv_path = Path(path)
    if not csv_path.exists():
        return pd.DataFrame()
    return pd.read_csv(csv_path)


@st.cache_resource(show_spinner=False)
def cached_artifacts() -> dict[str, Any] | None:
    """Load model artifacts once for the app session."""

    try:
        return load_model_artifacts()
    except FileNotFoundError:
        return None


def require_trained_model() -> dict[str, Any] | None:
    """Display a helpful model-missing message."""

    artifacts = cached_artifacts()
    if artifacts is None:
        st.warning("Train the model first with `python train_pipeline.py --input data/tickets.csv`.")
    return artifacts


def prediction_for_single_row(ticket: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run app-local single prediction and SHAP explanation."""

    artifacts = load_model_artifacts()
    processed = preprocess_dataframe(pd.DataFrame([ticket]))
    engineered, _ = engineer_features(
        processed, encoders=artifacts["encoders"], fit_encoders=False
    )
    embedding_model = load_embedding_model(artifacts["embedding_model_name"])
    pseudo_labeled, embeddings = generate_pseudo_labels(engineered, embedding_model=embedding_model)
    matrix = build_inference_matrix(pseudo_labeled, artifacts["tfidf"], embeddings)
    probabilities = get_binary_probabilities(artifacts["model"], matrix)
    result = pseudo_labeled.copy()
    result["mismatch_probability"] = probabilities
    result["predicted_priority_mismatch"] = (probabilities >= CONFIG.training.decision_threshold).astype(int)
    result["priority_mismatch"] = result["predicted_priority_mismatch"]
    result["confidence"] = result[["mismatch_probability"]].assign(
        inverse=1.0 - result["mismatch_probability"]
    ).max(axis=1)
    explanation = explain_single_prediction(artifacts["model"], matrix, artifacts["feature_names"])
    return result, explanation


def page_dashboard() -> None:
    """Dashboard page."""

    st.title("Support Integrity Auditor")
    df = load_table(str(PREDICTIONS_PATH))
    if df.empty:
        df = load_table(str(PSEUDO_LABELS_PATH))
    if df.empty:
        st.info("No processed predictions found. Train the model to populate the dashboard.")
        return

    mismatch_col = "predicted_priority_mismatch" if "predicted_priority_mismatch" in df.columns else "priority_mismatch"
    total = len(df)
    mismatch_rate = float(df[mismatch_col].mean() * 100)
    hidden = int((df["mismatch_type"] == CONFIG.labels.hidden_crisis_label).sum())
    false_alarm = int((df["mismatch_type"] == CONFIG.labels.false_alarm_label).sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Tickets", f"{total:,}")
    col2.metric("Mismatch Rate", f"{mismatch_rate:.1f}%")
    col3.metric("Hidden Crisis", f"{hidden:,}")
    col4.metric("False Alarm", f"{false_alarm:,}")

    figures = dashboard_figures(df.assign(priority_mismatch=df[mismatch_col]))
    left, right = st.columns(2)
    left.plotly_chart(figures["priority_distribution"], use_container_width=True)
    right.plotly_chart(figures["predicted_severity_distribution"], use_container_width=True)
    left.plotly_chart(figures["mismatch_distribution"], use_container_width=True)
    right.plotly_chart(figures["resolution_time_histogram"], use_container_width=True)


def page_single_prediction() -> None:
    """Single prediction page."""

    st.title("Single Prediction")
    if require_trained_model() is None:
        return

    with st.form("single_prediction_form"):
        subject = st.text_input("Subject", "Cannot login to production dashboard")
        description = st.text_area(
            "Description",
            "All administrators are locked out and payroll processing is blocked.",
            height=140,
        )
        assigned_priority = st.selectbox("Assigned Priority", list(CONFIG.labels.severity_order), index=1)
        resolution_time = st.number_input("Resolution Time Hours", min_value=0.0, value=8.0, step=1.0)
        customer_tier = st.selectbox("Customer Tier", ["Enterprise", "Business", "Pro", "Basic", "Free"])
        channel = st.selectbox("Channel", ["Email", "Chat", "Phone", "Web", "Social"])
        ticket_type = st.selectbox("Ticket Type", ["Incident", "Billing", "Access", "Security", "Question", "Feedback"])
        submitted = st.form_submit_button("Audit Ticket")

    if submitted:
        ticket = {
            "ticket_id": "MANUAL-001",
            "subject": subject,
            "description": description,
            "priority": assigned_priority,
            "resolution_time_hours": resolution_time,
            "customer_tier": customer_tier,
            "channel": channel,
            "ticket_type": ticket_type,
        }
        result, explanation = prediction_for_single_row(ticket)
        row = result.iloc[0]
        dossier = generate_dossier(row)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Predicted Severity", row["predicted_severity"])
        col2.metric("Assigned Priority", row["assigned_priority_normalized"])
        col3.metric("Mismatch", "Yes" if row["priority_mismatch"] else "No")
        col4.metric("Confidence", f"{row['confidence']:.2f}")
        st.metric("Severity Delta", int(row["severity_delta"]))
        st.subheader("Evidence Dossier")
        st.json(dossier)
        st.subheader("SHAP Explanation")
        st.json(explanation)


def page_batch_prediction() -> None:
    """Batch prediction page."""

    st.title("Batch Prediction")
    if require_trained_model() is None:
        return

    uploaded = st.file_uploader("Upload ticket CSV", type=["csv"])
    if uploaded is None:
        return

    df = pd.read_csv(uploaded)
    with st.spinner("Auditing tickets..."):
        predictions = predict_dataframe(df, include_dossiers=True)
    st.dataframe(predictions, use_container_width=True)
    st.download_button(
        "Download Predictions",
        predictions.to_csv(index=False),
        file_name="sia_predictions.csv",
        mime="text/csv",
    )


def page_analytics() -> None:
    """Analytics page with filters."""

    st.title("Analytics")
    df = load_table(str(PREDICTIONS_PATH))
    if df.empty:
        df = load_table(str(PSEUDO_LABELS_PATH))
    if df.empty:
        st.info("No analytics data found.")
        return

    search = st.text_input("Search tickets")
    channel_values = sorted(df[CONFIG.text_columns.channel].dropna().astype(str).unique())
    selected_channels = st.multiselect("Channel", channel_values, default=channel_values)
    filtered = df[df[CONFIG.text_columns.channel].astype(str).isin(selected_channels)]
    if search:
        mask = (
            filtered["raw_text"].fillna("").str.contains(search, case=False, regex=False)
            | filtered[CONFIG.text_columns.ticket_id].astype(str).str.contains(search, case=False, regex=False)
        )
        filtered = filtered[mask]

    st.dataframe(filtered, use_container_width=True)
    col1, col2 = st.columns(2)
    col1.plotly_chart(channel_analysis(filtered), use_container_width=True)
    col2.plotly_chart(customer_tier_analysis(filtered), use_container_width=True)
    col1.plotly_chart(ticket_type_analysis(filtered), use_container_width=True)
    col2.plotly_chart(resolution_time_histogram(filtered), use_container_width=True)
    st.download_button(
        "Export Processed CSV",
        filtered.to_csv(index=False),
        file_name="sia_filtered_processed.csv",
        mime="text/csv",
    )


def page_model_performance() -> None:
    """Model performance page."""

    st.title("Model Performance")
    if not METRICS_REPORT_PATH.exists():
        st.info("No metrics found. Run training first.")
        return

    metrics = load_json(METRICS_REPORT_PATH)
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    col2.metric("Precision", f"{metrics['precision']:.3f}")
    col3.metric("Recall", f"{metrics['recall']:.3f}")
    col4.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
    col5.metric("ROC AUC", f"{metrics['roc_auc']:.3f}")
    st.plotly_chart(confusion_matrix_figure(metrics["confusion_matrix"]), use_container_width=True)

    if SHAP_GLOBAL_PATH.exists():
        importance = pd.read_csv(SHAP_GLOBAL_PATH)
        st.plotly_chart(feature_importance_figure(importance), use_container_width=True)


def page_evidence_dossiers() -> None:
    """Evidence dossier page."""

    st.title("Evidence Dossiers")
    if not DOSSIERS_PATH.exists():
        st.info("No dossiers found. Run training or prediction first.")
        return
    dossiers = json.loads(DOSSIERS_PATH.read_text(encoding="utf-8"))
    query = st.text_input("Search dossier JSON")
    filtered = dossiers
    if query:
        filtered = [item for item in dossiers if query.lower() in json.dumps(item).lower()]
    st.write(f"{len(filtered)} dossier(s)")
    for dossier in filtered[:50]:
        with st.expander(f"Ticket {dossier.get('ticket_id', '')}"):
            st.json(dossier)


def page_adversarial_testing() -> None:
    """Adversarial testing page."""

    st.title("Adversarial Testing")
    if require_trained_model() is None:
        return

    if st.button("Run Adversarial Suite"):
        tickets = create_adversarial_tickets()
        predictions = predict_dataframe(tickets, include_dossiers=False)
        predictions["adversarial_case"] = tickets["adversarial_case"]
        predictions.to_csv(ADVERSARIAL_RESULTS_PATH, index=False)
        st.dataframe(predictions, use_container_width=True)
        return

    existing = load_table(str(ADVERSARIAL_RESULTS_PATH))
    if existing.empty:
        st.dataframe(create_adversarial_tickets(), use_container_width=True)
    else:
        st.dataframe(existing, use_container_width=True)


def main() -> None:
    """Render the Streamlit app."""

    pages = {
        "Dashboard": page_dashboard,
        "Single Prediction": page_single_prediction,
        "Batch Prediction": page_batch_prediction,
        "Analytics": page_analytics,
        "Model Performance": page_model_performance,
        "Evidence Dossiers": page_evidence_dossiers,
        "Adversarial Testing": page_adversarial_testing,
    }
    st.sidebar.title("SIA")
    selected = st.sidebar.radio("Navigation", list(pages.keys()))
    pages[selected]()


if __name__ == "__main__":
    main()

