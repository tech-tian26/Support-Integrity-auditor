"""Configuration for the Support Integrity Auditor project."""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_NAME = "Support Integrity Auditor"
PACKAGE_NAME = "support_integrity_auditor"
RANDOM_SEED = 42

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
REPORTS_DIR = BASE_DIR / "reports"

RAW_DATA_PATH = DATA_DIR / "tickets.csv"
PROCESSED_DATA_PATH = OUTPUTS_DIR / "processed_tickets.csv"
PSEUDO_LABELS_PATH = OUTPUTS_DIR / "pseudo_labeled_tickets.csv"
PREDICTIONS_PATH = OUTPUTS_DIR / "predictions.csv"
ADVERSARIAL_RESULTS_PATH = OUTPUTS_DIR / "adversarial_predictions.csv"
DOSSIERS_PATH = OUTPUTS_DIR / "evidence_dossiers.json"

MODEL_PATH = MODELS_DIR / "model.pkl"
TFIDF_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
ENCODERS_PATH = MODELS_DIR / "label_encoders.pkl"
CONFIG_PATH = MODELS_DIR / "config.json"
EMBEDDING_MODEL_NAME_PATH = MODELS_DIR / "embedding_model_name.txt"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.json"
THRESHOLD_PATH = MODELS_DIR / "decision_threshold.json"

ABLATION_REPORT_PATH = REPORTS_DIR / "ablation_study.md"
METRICS_REPORT_PATH = REPORTS_DIR / "metrics.json"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.txt"
SHAP_GLOBAL_PATH = REPORTS_DIR / "shap_global_importance.csv"
SHAP_LOCAL_PATH = REPORTS_DIR / "shap_local_explanations.json"


def ensure_project_dirs() -> None:
    """Create required project folders."""

    for path in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR, REPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Set deterministic seeds for supported libraries."""

    random.seed(seed)
    np.random.seed(seed)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure concise process logging."""

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


@dataclass(frozen=True)
class TextColumns:
    """Canonical dataset column names.

    The preprocessing layer also supports common aliases and normalizes them to
    these names.
    """

    ticket_id: str = "ticket_id"
    subject: str = "subject"
    description: str = "description"
    assigned_priority: str = "priority"
    resolution_time: str = "resolution_time_hours"
    customer_tier: str = "customer_tier"
    channel: str = "channel"
    ticket_type: str = "ticket_type"


@dataclass(frozen=True)
class LabelConfig:
    """Severity and mismatch label configuration."""

    severity_order: tuple[str, ...] = ("Low", "Medium", "High", "Critical")
    mismatch_negative_label: int = 0
    mismatch_positive_label: int = 1
    hidden_crisis_label: str = "Hidden Crisis"
    false_alarm_label: str = "False Alarm"
    matched_label: str = "Matched"
    priority_aliases: dict[str, str] = field(
        default_factory=lambda: {
            "p0": "Critical",
            "p1": "High",
            "p2": "Medium",
            "p3": "Low",
            "p4": "Low",
            "sev1": "Critical",
            "sev2": "High",
            "sev3": "Medium",
            "sev4": "Low",
            "blocker": "Critical",
            "critical": "Critical",
            "urgent": "Critical",
            "high": "High",
            "major": "High",
            "medium": "Medium",
            "normal": "Medium",
            "moderate": "Medium",
            "low": "Low",
            "minor": "Low",
            "trivial": "Low",
        }
    )


@dataclass(frozen=True)
class PreprocessingConfig:
    """Text preprocessing settings."""

    remove_stopwords: bool = True
    lemmatize: bool = True
    min_token_length: int = 2
    text_na_value: str = ""
    categorical_na_value: str = "Unknown"
    numeric_na_strategy: str = "median"
    duplicate_subset: tuple[str, ...] = ("subject", "description")


@dataclass(frozen=True)
class FeatureConfig:
    """Feature construction and vectorization settings."""

    tfidf_max_features: int = 8000
    tfidf_ngram_range: tuple[int, int] = (1, 2)
    tfidf_min_df: int = 2
    tfidf_max_df: float = 0.95
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 64
    numeric_features: tuple[str, ...] = (
        "subject_length",
        "description_length",
        "word_count",
        "character_count",
        "average_word_length",
        "capital_letter_ratio",
        "exclamation_count",
        "question_count",
        "urgency_keyword_count",
        "negative_sentiment_score",
        "escalation_phrase_indicator",
        "security_keyword_indicator",
        "payment_keyword_indicator",
        "outage_keyword_indicator",
        "crash_keyword_indicator",
        "login_failure_indicator",
        "resolution_time_normalized",
    )
    categorical_features: tuple[str, ...] = (
        "resolution_time_bucket_encoded",
        "customer_tier_encoded",
        "ticket_type_encoded",
        "ticket_channel_encoded",
    )


@dataclass(frozen=True)
class PseudoLabelConfig:
    """Pseudo-label signal settings."""

    rule_weight: float = 0.40
    semantic_weight: float = 0.40
    resolution_weight: float = 0.20
    low_threshold: float = 0.25
    medium_threshold: float = 0.50
    high_threshold: float = 0.75
    prototype_urgent_tickets: tuple[str, ...] = (
        "Production outage means all customers cannot access the system.",
        "Critical payment failure is blocking checkout for enterprise clients.",
        "Security breach with possible customer data exposure.",
        "Application crash caused data loss and urgent business impact.",
        "Users cannot login and account operations are fully blocked.",
        "Refund processing failed for many customers and requires escalation.",
        "Database corruption is causing repeated transaction failures.",
        "Service is unavailable after deployment and support queue is escalating.",
    )
    critical_keywords: tuple[str, ...] = (
        "critical",
        "security breach",
        "data breach",
        "data loss",
        "system down",
        "production down",
        "service unavailable",
        "outage",
        "cannot access",
        "cannot login",
        "blocked account",
        "blocked",
        "crash",
        "system crash",
        "payment failed",
        "payment failure",
        "fraud",
        "compromised",
        "database corruption",
        "sev1",
        "p0",
    )
    high_keywords: tuple[str, ...] = (
        "urgent",
        "escalate",
        "escalation",
        "refund",
        "failed",
        "failure",
        "timeout",
        "major issue",
        "broken",
        "unable to",
        "business impact",
        "vip",
        "enterprise",
        "chargeback",
        "checkout",
        "sev2",
        "p1",
    )
    medium_keywords: tuple[str, ...] = (
        "delay",
        "delayed",
        "incorrect",
        "error",
        "issue",
        "problem",
        "question",
        "help",
        "slow",
        "warning",
        "refund status",
    )


@dataclass(frozen=True)
class TrainingConfig:
    """Training and evaluation settings."""

    test_size: float = 0.20
    n_splits: int = 5
    optuna_trials: int = 25
    optuna_timeout_seconds: int | None = None
    smote_k_neighbors: int = 5
    decision_threshold: float = 0.50
    shap_sample_size: int = 500
    local_explanation_sample_size: int = 10


@dataclass(frozen=True)
class XGBoostSearchSpace:
    """Compact Optuna search space for a single XGBoost classifier."""

    n_estimators_min: int = 150
    n_estimators_max: int = 500
    max_depth_min: int = 3
    max_depth_max: int = 8
    learning_rate_min: float = 0.01
    learning_rate_max: float = 0.20
    subsample_min: float = 0.65
    subsample_max: float = 1.00
    colsample_bytree_min: float = 0.65
    colsample_bytree_max: float = 1.00
    reg_alpha_min: float = 0.0
    reg_alpha_max: float = 2.0
    reg_lambda_min: float = 0.5
    reg_lambda_max: float = 5.0
    min_child_weight_min: int = 1
    min_child_weight_max: int = 10


@dataclass(frozen=True)
class AppConfig:
    """Streamlit defaults."""

    page_title: str = PROJECT_NAME
    page_icon: str = "SIA"
    layout: str = "wide"
    sample_rows: int = 200


@dataclass(frozen=True)
class ProjectConfig:
    """Aggregate immutable project config."""

    seed: int = RANDOM_SEED
    text_columns: TextColumns = field(default_factory=TextColumns)
    labels: LabelConfig = field(default_factory=LabelConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    pseudo_labeling: PseudoLabelConfig = field(default_factory=PseudoLabelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    xgboost_search: XGBoostSearchSpace = field(default_factory=XGBoostSearchSpace)
    app: AppConfig = field(default_factory=AppConfig)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable config."""

        return asdict(self)

    def save(self, path: Path = CONFIG_PATH) -> None:
        """Persist config artifact."""

        ensure_project_dirs()
        with path.open("w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=2, sort_keys=True)


CONFIG = ProjectConfig()


def validate_signal_weights(config: ProjectConfig = CONFIG) -> None:
    """Ensure pseudo-label fusion weights sum to one."""

    weights_sum = (
        config.pseudo_labeling.rule_weight
        + config.pseudo_labeling.semantic_weight
        + config.pseudo_labeling.resolution_weight
    )
    if not np.isclose(weights_sum, 1.0):
        raise ValueError(f"Pseudo-label weights must sum to 1.0, got {weights_sum:.4f}.")


def load_saved_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load persisted JSON config."""

    if not path.exists():
        raise FileNotFoundError(f"Configuration artifact not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def initialize_runtime(config: ProjectConfig = CONFIG) -> None:
    """Prepare directories, logging, deterministic seed, and validation."""

    ensure_project_dirs()
    configure_logging()
    set_global_seed(config.seed)
    validate_signal_weights(config)
