"""Data preprocessing for support ticket text and metadata."""

from __future__ import annotations

import logging
import re
import string
from functools import lru_cache
from typing import Any

import nltk
import pandas as pd
import spacy
from bs4 import BeautifulSoup
from nltk.corpus import stopwords

from config import CONFIG
from utils import ensure_ticket_id, normalize_columns, normalize_priority, require_columns


LOGGER = logging.getLogger(__name__)

COLUMN_MAPPING = {
    "Ticket_ID": "ticket_id",
    "Ticket_Subject": "subject",
    "Ticket_Description": "description",
    "Priority_Level": "priority",
    "Ticket_Channel": "channel",
    "Resolution_Time_Hours": "resolution_time_hours",
    "Issue_Category": "ticket_type",
    "Customer_Email": "customer_tier",
}


def rename_kaggle_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename official Kaggle support-ticket columns to internal names."""

    rename_map = {
        source: target
        for source, target in COLUMN_MAPPING.items()
        if source in df.columns and target not in df.columns
    }
    if not rename_map:
        return df.copy()
    return df.rename(columns=rename_map)


def _download_nltk_resource(resource: str, path: str) -> None:
    """Download an NLTK resource only when it is unavailable."""

    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource, quiet=True)


@lru_cache(maxsize=1)
def get_stopwords() -> set[str]:
    """Load English stopwords with a fallback for offline environments."""

    try:
        _download_nltk_resource("stopwords", "corpora/stopwords")
        return set(stopwords.words("english"))
    except Exception as exc:  # pragma: no cover - offline fallback
        LOGGER.warning("Falling back to built-in stopword list: %s", exc)
        return {
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "be",
            "by",
            "for",
            "from",
            "has",
            "in",
            "is",
            "it",
            "of",
            "on",
            "or",
            "that",
            "the",
            "to",
            "was",
            "were",
            "with",
        }


@lru_cache(maxsize=1)
def get_spacy_model() -> Any:
    """Load a spaCy English model, falling back to a blank lemmatizer-free model."""

    try:
        return spacy.load("en_core_web_sm", disable=["ner", "parser"])
    except OSError:
        LOGGER.warning(
            "spaCy model en_core_web_sm is unavailable. "
            "Using spacy.blank('en'); lemmatization quality will be reduced."
        )
        return spacy.blank("en")


def remove_html(text: str) -> str:
    """Strip HTML tags from text."""

    return BeautifulSoup(text, "html.parser").get_text(" ")


def normalize_numbers(text: str) -> str:
    """Replace numeric spans with a stable token."""

    return re.sub(r"\b\d+(?:[.,]\d+)?\b", " number ", text)


def clean_text(text: Any, *, lemmatize: bool | None = None) -> str:
    """Clean, normalize, optionally lemmatize, and remove stopwords from text."""

    config = CONFIG.preprocessing
    should_lemmatize = config.lemmatize if lemmatize is None else lemmatize
    if text is None or pd.isna(text):
        return config.text_na_value

    cleaned = str(text)
    cleaned = remove_html(cleaned)
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    cleaned = cleaned.lower()
    cleaned = normalize_numbers(cleaned)
    cleaned = cleaned.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    tokens = cleaned.split()
    if config.remove_stopwords:
        stop_words = get_stopwords()
        tokens = [token for token in tokens if token not in stop_words]
    tokens = [token for token in tokens if len(token) >= config.min_token_length]

    if should_lemmatize and tokens:
        nlp = get_spacy_model()
        if "lemmatizer" in nlp.pipe_names or nlp.lang == "en":
            doc = nlp(" ".join(tokens))
            lemmas = [
                token.lemma_.strip().lower()
                for token in doc
                if token.text.strip() and token.lemma_.strip() != "-PRON-"
            ]
            tokens = [lemma for lemma in lemmas if lemma]

    return " ".join(tokens)


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute text, categorical, and numeric columns deterministically."""

    result = df.copy()
    columns = CONFIG.text_columns
    text_columns = [columns.subject, columns.description]
    categorical_columns = [
        columns.assigned_priority,
        columns.customer_tier,
        columns.channel,
        columns.ticket_type,
    ]

    for column in text_columns:
        if column not in result.columns:
            result[column] = CONFIG.preprocessing.text_na_value
        result[column] = result[column].fillna(CONFIG.preprocessing.text_na_value).astype(str)

    for column in categorical_columns:
        if column not in result.columns:
            result[column] = CONFIG.preprocessing.categorical_na_value
        result[column] = (
            result[column]
            .fillna(CONFIG.preprocessing.categorical_na_value)
            .astype(str)
            .str.strip()
            .replace("", CONFIG.preprocessing.categorical_na_value)
        )

    if columns.resolution_time not in result.columns:
        result[columns.resolution_time] = 0.0
    result[columns.resolution_time] = pd.to_numeric(
        result[columns.resolution_time], errors="coerce"
    )
    median_value = result[columns.resolution_time].median()
    if pd.isna(median_value):
        median_value = 0.0
    result[columns.resolution_time] = result[columns.resolution_time].fillna(median_value)
    result[columns.resolution_time] = result[columns.resolution_time].clip(lower=0.0)
    return result


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate tickets using configured text columns when available."""

    subset = [
        column for column in CONFIG.preprocessing.duplicate_subset if column in df.columns
    ]
    if not subset:
        return df.drop_duplicates().reset_index(drop=True)
    before = len(df)
    result = df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)
    LOGGER.info("Removed %d duplicate ticket rows", before - len(result))
    return result


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full deterministic preprocessing workflow."""

    columns = CONFIG.text_columns
    result = normalize_columns(rename_kaggle_columns(df))
    require_columns(result, [columns.subject, columns.description, columns.assigned_priority])
    result = ensure_ticket_id(result, columns.ticket_id)
    result = remove_duplicates(result)
    result = impute_missing_values(result)

    result["assigned_priority_normalized"] = result[columns.assigned_priority].apply(
        normalize_priority
    )
    result["raw_text"] = (
        result[columns.subject].astype(str) + " " + result[columns.description].astype(str)
    ).str.strip()
    result["clean_subject"] = result[columns.subject].apply(clean_text)
    result["clean_description"] = result[columns.description].apply(clean_text)
    result["clean_text"] = (
        result["clean_subject"].fillna("") + " " + result["clean_description"].fillna("")
    ).str.strip()

    return result.reset_index(drop=True)


def preprocess_single_ticket(ticket: dict[str, Any]) -> pd.DataFrame:
    """Preprocess one ticket dictionary into a single-row dataframe."""

    return preprocess_dataframe(pd.DataFrame([ticket]))

