"""Structured evidence dossier generation."""

from __future__ import annotations

from typing import Any

import pandas as pd

from config import CONFIG, DOSSIERS_PATH
from feature_engineering import feature_evidence_from_row
from utils import dataframe_records, mismatch_type_from_delta, save_json, severity_delta


def build_constraint_analysis(row: pd.Series) -> dict[str, Any]:
    """Summarize only observable constraints from available ticket information."""

    columns = CONFIG.text_columns
    available_fields = [
        field
        for field in (
            columns.ticket_id,
            columns.subject,
            columns.description,
            columns.assigned_priority,
            columns.resolution_time,
            columns.customer_tier,
            columns.channel,
            columns.ticket_type,
        )
        if field in row.index and pd.notna(row.get(field))
    ]
    return {
        "available_ticket_fields": available_fields,
        "uses_assigned_priority_for_severity_inference": False,
        "uses_external_or_hallucinated_information": False,
        "limitations": (
            "Severity is inferred from ticket text, metadata, semantic similarity, "
            "and resolution time only. Customer intent, actual incident logs, and "
            "business impact outside the dataset are not assumed."
        ),
    }


def build_feature_evidence(row: pd.Series) -> list[dict[str, Any]]:
    """Build weighted evidence records for a ticket."""

    evidence = feature_evidence_from_row(row)
    evidence.extend(
        [
            {
                "signal": "Rule severity score",
                "dataset_field": "raw_text",
                "actual_value": float(row.get("rule_score", 0.0)),
                "weight": CONFIG.pseudo_labeling.rule_weight,
                "reason": "Weighted deterministic keyword and phrase severity score.",
            },
            {
                "signal": "Semantic urgency score",
                "dataset_field": "raw_text",
                "actual_value": float(row.get("semantic_score", 0.0)),
                "weight": CONFIG.pseudo_labeling.semantic_weight,
                "reason": "Similarity to urgent ticket prototypes using sentence embeddings.",
            },
            {
                "signal": "Resolution severity score",
                "dataset_field": CONFIG.text_columns.resolution_time,
                "actual_value": float(row.get("resolution_score", 0.0)),
                "weight": CONFIG.pseudo_labeling.resolution_weight,
                "reason": "Normalized resolution duration used as indirect severity evidence.",
            },
        ]
    )
    return evidence


def generate_dossier(row: pd.Series) -> dict[str, Any]:
    """Generate one structured evidence dossier."""

    assigned = row.get("assigned_priority_normalized", row.get(CONFIG.text_columns.assigned_priority))
    predicted = row.get("predicted_severity", "Medium")
    delta = int(row.get("severity_delta", severity_delta(predicted, assigned)))
    mismatch = int(row.get("predicted_priority_mismatch", row.get("priority_mismatch", delta != 0)))
    confidence = float(row.get("confidence", row.get("pseudo_label_confidence", 0.5)))

    return {
        "ticket_id": str(row.get(CONFIG.text_columns.ticket_id, "")),
        "assigned_priority": str(assigned),
        "predicted_severity": str(predicted),
        "priority_mismatch": bool(mismatch),
        "mismatch_type": str(row.get("mismatch_type", mismatch_type_from_delta(delta))),
        "severity_delta": delta,
        "confidence": confidence,
        "feature_evidence": build_feature_evidence(row),
        "constraint_analysis": build_constraint_analysis(row),
    }


def generate_dossiers(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Generate dossiers for every row in a dataframe."""

    dossiers = [generate_dossier(row) for _, row in df.iterrows()]
    save_json(dossiers, DOSSIERS_PATH)
    return dossiers


def dossiers_to_dataframe(dossiers: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten dossier metadata for Streamlit display."""

    return pd.DataFrame(dataframe_records(pd.DataFrame(dossiers)))

