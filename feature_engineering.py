"""Feature engineering for support ticket mismatch detection."""

from __future__ import annotations

import logging
import re
from typing import Any

import nltk
import numpy as np
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.preprocessing import LabelEncoder

from config import CONFIG
from utils import contains_any, keyword_count, min_max_scale, safe_string


LOGGER = logging.getLogger(__name__)


URGENCY_KEYWORDS = (
    "urgent",
    "critical",
    "asap",
    "immediately",
    "blocked",
    "down",
    "outage",
    "failed",
    "failure",
    "cannot",
    "unable",
    "escalate",
    "escalation",
    "production",
)
ESCALATION_PHRASES = (
    "escalate",
    "escalation",
    "manager",
    "executive",
    "sla breach",
    "legal",
    "urgent attention",
)
SECURITY_KEYWORDS = (
    "security",
    "breach",
    "compromised",
    "fraud",
    "phishing",
    "malware",
    "unauthorized",
    "data leak",
    "data breach",
)
PAYMENT_KEYWORDS = (
    "payment",
    "billing",
    "invoice",
    "charge",
    "checkout",
    "transaction",
    "refund",
    "card",
    "subscription",
)
OUTAGE_KEYWORDS = (
    "outage",
    "down",
    "unavailable",
    "offline",
    "system down",
    "service unavailable",
    "production down",
)
CRASH_KEYWORDS = ("crash", "crashed", "exception", "fatal", "freeze", "hang")
LOGIN_FAILURE_KEYWORDS = (
    "cannot login",
    "can't login",
    "unable to login",
    "login failed",
    "locked out",
    "cannot access account",
)


def _download_vader() -> None:
    """Download VADER lexicon if required."""

    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)


def get_sentiment_analyzer() -> SentimentIntensityAnalyzer | None:
    """Return VADER sentiment analyzer, or None if unavailable."""

    try:
        _download_vader()
        return SentimentIntensityAnalyzer()
    except Exception as exc:  # pragma: no cover - offline fallback
        LOGGER.warning("VADER sentiment unavailable; using lexical fallback: %s", exc)
        return None


def negative_sentiment_score(text: str, analyzer: SentimentIntensityAnalyzer | None) -> float:
    """Compute normalized negative sentiment score."""

    if analyzer is not None:
        return float(analyzer.polarity_scores(text)["neg"])

    negative_terms = (
        "angry",
        "bad",
        "broken",
        "crash",
        "failed",
        "failure",
        "frustrated",
        "terrible",
        "unhappy",
        "worst",
    )
    words = re.findall(r"\b\w+\b", text.lower())
    if not words:
        return 0.0
    return min(keyword_count(text, negative_terms) / max(len(words), 1), 1.0)


def average_word_length(text: str) -> float:
    """Return average token length."""

    words = re.findall(r"\b\w+\b", safe_string(text))
    if not words:
        return 0.0
    return float(np.mean([len(word) for word in words]))


def capital_letter_ratio(text: str) -> float:
    """Return ratio of uppercase alphabetic characters."""

    raw = safe_string(text)
    letters = [char for char in raw if char.isalpha()]
    if not letters:
        return 0.0
    uppercase = [char for char in letters if char.isupper()]
    return len(uppercase) / len(letters)


def bucket_resolution_time(hours: float) -> str:
    """Bucket resolution time into stable operational bands."""

    if hours <= 4:
        return "0-4h"
    if hours <= 24:
        return "4-24h"
    if hours <= 72:
        return "1-3d"
    if hours <= 168:
        return "3-7d"
    return "7d+"


def fit_label_encoders(df: pd.DataFrame) -> dict[str, LabelEncoder]:
    """Fit label encoders for configured categorical columns."""

    columns = CONFIG.text_columns
    encoder_inputs = {
        "resolution_time_bucket": df["resolution_time_bucket"],
        "customer_tier": df[columns.customer_tier],
        "ticket_type": df[columns.ticket_type],
        "channel": df[columns.channel],
    }
    encoders: dict[str, LabelEncoder] = {}
    for name, series in encoder_inputs.items():
        encoder = LabelEncoder()
        values = series.fillna(CONFIG.preprocessing.categorical_na_value).astype(str)
        encoder.fit(values)
        encoders[name] = encoder
    return encoders


def _safe_label_transform(encoder: LabelEncoder, values: pd.Series) -> np.ndarray:
    """Transform labels while mapping unseen categories to Unknown when possible."""

    string_values = values.fillna(CONFIG.preprocessing.categorical_na_value).astype(str)
    known = set(encoder.classes_)
    fallback = (
        CONFIG.preprocessing.categorical_na_value
        if CONFIG.preprocessing.categorical_na_value in known
        else encoder.classes_[0]
    )
    mapped = string_values.apply(lambda value: value if value in known else fallback)
    return encoder.transform(mapped)


def apply_label_encoders(
    df: pd.DataFrame, encoders: dict[str, LabelEncoder]
) -> pd.DataFrame:
    """Apply fitted label encoders to engineered categorical columns."""

    result = df.copy()
    columns = CONFIG.text_columns
    result["resolution_time_bucket_encoded"] = _safe_label_transform(
        encoders["resolution_time_bucket"], result["resolution_time_bucket"]
    )
    result["customer_tier_encoded"] = _safe_label_transform(
        encoders["customer_tier"], result[columns.customer_tier]
    )
    result["ticket_type_encoded"] = _safe_label_transform(
        encoders["ticket_type"], result[columns.ticket_type]
    )
    result["ticket_channel_encoded"] = _safe_label_transform(
        encoders["channel"], result[columns.channel]
    )
    return result


def engineer_features(
    df: pd.DataFrame,
    encoders: dict[str, LabelEncoder] | None = None,
    *,
    fit_encoders: bool = False,
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """Create metadata and rule-indicator features.

    Returns the engineered dataframe and the fitted or reused label encoders.
    """

    columns = CONFIG.text_columns
    result = df.copy()
    analyzer = get_sentiment_analyzer()
    raw_text = result.get("raw_text", result["clean_text"]).fillna("").astype(str)
    clean_text = result["clean_text"].fillna("").astype(str)

    result["subject_length"] = result[columns.subject].fillna("").astype(str).str.len()
    result["description_length"] = result[columns.description].fillna("").astype(str).str.len()
    result["word_count"] = clean_text.apply(lambda text: len(text.split()))
    result["character_count"] = raw_text.str.len()
    result["average_word_length"] = clean_text.apply(average_word_length)
    result["capital_letter_ratio"] = raw_text.apply(capital_letter_ratio)
    result["exclamation_count"] = raw_text.str.count("!")
    result["question_count"] = raw_text.str.count(r"\?")
    result["urgency_keyword_count"] = raw_text.apply(
        lambda text: keyword_count(text, URGENCY_KEYWORDS)
    )
    result["negative_sentiment_score"] = raw_text.apply(
        lambda text: negative_sentiment_score(text, analyzer)
    )
    result["escalation_phrase_indicator"] = raw_text.apply(
        lambda text: contains_any(text, ESCALATION_PHRASES)
    )
    result["security_keyword_indicator"] = raw_text.apply(
        lambda text: contains_any(text, SECURITY_KEYWORDS)
    )
    result["payment_keyword_indicator"] = raw_text.apply(
        lambda text: contains_any(text, PAYMENT_KEYWORDS)
    )
    result["outage_keyword_indicator"] = raw_text.apply(
        lambda text: contains_any(text, OUTAGE_KEYWORDS)
    )
    result["crash_keyword_indicator"] = raw_text.apply(
        lambda text: contains_any(text, CRASH_KEYWORDS)
    )
    result["login_failure_indicator"] = raw_text.apply(
        lambda text: contains_any(text, LOGIN_FAILURE_KEYWORDS)
    )
    result["resolution_time_normalized"] = min_max_scale(result[columns.resolution_time])
    result["resolution_time_bucket"] = result[columns.resolution_time].apply(
        bucket_resolution_time
    )

    if fit_encoders or encoders is None:
        encoders = fit_label_encoders(result)
    result = apply_label_encoders(result, encoders)

    for feature in CONFIG.features.numeric_features + CONFIG.features.categorical_features:
        result[feature] = pd.to_numeric(result[feature], errors="coerce").fillna(0.0)

    return result, encoders


def get_metadata_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return model-ready engineered metadata features."""

    feature_names = list(CONFIG.features.numeric_features + CONFIG.features.categorical_features)
    missing = [feature for feature in feature_names if feature not in df.columns]
    if missing:
        raise ValueError(f"Missing engineered feature(s): {', '.join(missing)}")
    return df[feature_names].astype(float)


def feature_evidence_from_row(row: pd.Series) -> list[dict[str, Any]]:
    """Build concise feature evidence records from an engineered row."""

    return [
        {
            "signal": "Rule-based metadata",
            "dataset_field": "raw_text",
            "actual_value": int(row.get("urgency_keyword_count", 0)),
            "weight": CONFIG.pseudo_labeling.rule_weight,
            "reason": "Urgency keyword count contributes to rule severity.",
        },
        {
            "signal": "Security indicator",
            "dataset_field": "raw_text",
            "actual_value": int(row.get("security_keyword_indicator", 0)),
            "weight": CONFIG.pseudo_labeling.rule_weight,
            "reason": "Security terms raise inferred severity when present.",
        },
        {
            "signal": "Payment indicator",
            "dataset_field": "raw_text",
            "actual_value": int(row.get("payment_keyword_indicator", 0)),
            "weight": CONFIG.pseudo_labeling.rule_weight,
            "reason": "Payment disruption is a support severity indicator.",
        },
        {
            "signal": "Resolution time",
            "dataset_field": CONFIG.text_columns.resolution_time,
            "actual_value": float(row.get(CONFIG.text_columns.resolution_time, 0.0)),
            "weight": CONFIG.pseudo_labeling.resolution_weight,
            "reason": "Longer resolution time can indicate higher operational impact.",
        },
    ]

