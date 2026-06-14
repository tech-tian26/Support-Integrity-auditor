"""Shared utilities for Support Integrity Auditor."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd

from config import CONFIG, TextColumns, ensure_project_dirs


LOGGER = logging.getLogger(__name__)


COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "ticket_id": ("ticket_id", "id", "case_id", "issue_id", "request_id"),
    "subject": ("subject", "title", "summary", "ticket_subject"),
    "description": (
        "description",
        "body",
        "text",
        "message",
        "ticket_description",
        "details",
        "content",
    ),
    "priority": (
        "priority",
        "assigned_priority",
        "ticket_priority",
        "human_priority",
        "current_priority",
    ),
    "resolution_time_hours": (
        "resolution_time_hours",
        "resolution_hours",
        "time_to_resolve_hours",
        "resolution_time",
        "resolve_time",
        "time_to_resolution",
    ),
    "customer_tier": (
        "customer_tier",
        "tier",
        "account_tier",
        "plan",
        "customer_plan",
    ),
    "channel": ("channel", "ticket_channel", "source", "origin"),
    "ticket_type": ("ticket_type", "type", "category", "issue_type", "request_type"),
}


def save_joblib(obj: Any, path: Path) -> None:
    """Persist a Python artifact using joblib."""

    ensure_project_dirs()
    joblib.dump(obj, path)
    LOGGER.info("Saved artifact to %s", path)


def load_joblib(path: Path) -> Any:
    """Load a joblib artifact with a helpful error."""

    if not path.exists():
        raise FileNotFoundError(f"Required artifact not found: {path}")
    return joblib.load(path)


def save_json(data: Any, path: Path) -> None:
    """Write JSON with stable indentation."""

    ensure_project_dirs()
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
    LOGGER.info("Saved JSON to %s", path)


def load_json(path: Path) -> Any:
    """Load JSON from disk."""

    if not path.exists():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV file and normalize supported column aliases."""

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place the ticket CSV in the data folder."
        )
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset at {path} is empty.")
    return normalize_columns(df)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a dataframe to CSV."""

    ensure_project_dirs()
    df.to_csv(path, index=False)
    LOGGER.info("Saved CSV to %s", path)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common support-ticket column names to canonical names."""

    normalized = df.copy()
    lowered = {str(column).strip().lower(): column for column in normalized.columns}
    rename_map: dict[str, str] = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias.lower() in lowered:
                rename_map[lowered[alias.lower()]] = canonical
                break

    normalized = normalized.rename(columns=rename_map)
    return normalized


def require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    """Validate required columns are present."""

    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")


def ensure_ticket_id(df: pd.DataFrame, column: str | None = None) -> pd.DataFrame:
    """Ensure a stable ticket identifier exists."""

    result = df.copy()
    ticket_id_column = column or CONFIG.text_columns.ticket_id
    if ticket_id_column not in result.columns:
        result[ticket_id_column] = [f"TICKET-{idx + 1:06d}" for idx in range(len(result))]
    result[ticket_id_column] = result[ticket_id_column].astype(str)
    return result


def safe_string(value: Any, default: str = "") -> str:
    """Convert arbitrary values to clean strings."""

    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    return str(value).strip()


def safe_float(value: Any, default: float = 0.0) -> float:
    """Convert arbitrary values to finite floats."""

    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(parsed):
        return default
    return parsed


def normalize_priority(priority: Any, columns: TextColumns = CONFIG.text_columns) -> str:
    """Map assigned priority aliases to the canonical severity scale."""

    del columns
    raw = safe_string(priority, default="Medium")
    key = re.sub(r"\s+", " ", raw.lower()).strip()
    return CONFIG.labels.priority_aliases.get(key, raw.title() if raw else "Medium")


def severity_to_int(severity: str) -> int:
    """Convert severity label to ordered integer."""

    order = list(CONFIG.labels.severity_order)
    canonical = normalize_priority(severity)
    if canonical not in order:
        canonical = "Medium"
    return order.index(canonical)


def int_to_severity(value: int | float) -> str:
    """Convert ordered severity integer to label."""

    order = list(CONFIG.labels.severity_order)
    index = int(np.clip(round(float(value)), 0, len(order) - 1))
    return order[index]


def severity_delta(predicted_severity: str, assigned_priority: str) -> int:
    """Return signed severity delta between inferred and assigned priority."""

    return severity_to_int(predicted_severity) - severity_to_int(assigned_priority)


def mismatch_type_from_delta(delta: int) -> str:
    """Classify mismatch type from signed severity delta."""

    if delta > 0:
        return CONFIG.labels.hidden_crisis_label
    if delta < 0:
        return CONFIG.labels.false_alarm_label
    return CONFIG.labels.matched_label


def score_to_severity(score: float) -> str:
    """Map a normalized severity score to Low/Medium/High/Critical."""

    pseudo = CONFIG.pseudo_labeling
    bounded = float(np.clip(score, 0.0, 1.0))
    if bounded >= pseudo.high_threshold:
        return "Critical"
    if bounded >= pseudo.medium_threshold:
        return "High"
    if bounded >= pseudo.low_threshold:
        return "Medium"
    return "Low"


def min_max_scale(values: pd.Series | np.ndarray) -> np.ndarray:
    """Min-max scale numeric values to [0, 1] with constant-value protection."""

    array = np.asarray(values, dtype=float)
    array = np.nan_to_num(array, nan=np.nanmedian(array) if array.size else 0.0)
    if array.size == 0:
        return array
    minimum = float(np.min(array))
    maximum = float(np.max(array))
    if np.isclose(maximum, minimum):
        return np.zeros_like(array, dtype=float)
    return (array - minimum) / (maximum - minimum)


def keyword_count(text: str, keywords: Iterable[str]) -> int:
    """Count keyword or phrase occurrences using case-insensitive matching."""

    lowered = safe_string(text).lower()
    count = 0
    for keyword in keywords:
        pattern = r"\b" + re.escape(keyword.lower()) + r"\b"
        count += len(re.findall(pattern, lowered))
    return count


def contains_any(text: str, keywords: Iterable[str]) -> int:
    """Return 1 if any keyword appears in text, else 0."""

    return int(keyword_count(text, keywords) > 0)


def combine_text_fields(df: pd.DataFrame) -> pd.Series:
    """Combine subject and description into one modeling text column."""

    subject = df.get(CONFIG.text_columns.subject, pd.Series("", index=df.index)).fillna("")
    description = df.get(CONFIG.text_columns.description, pd.Series("", index=df.index)).fillna("")
    return (subject.astype(str) + " " + description.astype(str)).str.strip()


def dataframe_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert dataframe records to JSON-serializable dictionaries."""

    records = df.replace({np.nan: None}).to_dict(orient="records")
    return records


def get_binary_probabilities(model: Any, features: Any) -> np.ndarray:
    """Return positive-class probabilities from a fitted classifier."""

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        if probabilities.ndim == 2 and probabilities.shape[1] > 1:
            return probabilities[:, 1]
        return probabilities.ravel()
    if hasattr(model, "decision_function"):
        scores = model.decision_function(features)
        return 1.0 / (1.0 + np.exp(-scores))
    predictions = model.predict(features)
    return np.asarray(predictions, dtype=float)

