"""Evaluation metrics and reporting utilities."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    f1_score,
)

from config import (
    CLASSIFICATION_REPORT_PATH,
    CONFIG,
    METRICS_REPORT_PATH,
    OUTPUTS_DIR,
    PSEUDO_LABELS_PATH,
    REPORTS_DIR,
    initialize_runtime,
)
from feature_engineering import engineer_features
from model import build_inference_matrix, load_model_artifacts
from preprocessing import preprocess_dataframe
from pseudo_labeling import compute_embeddings, generate_pseudo_labels
from utils import get_binary_probabilities, read_csv, save_json, write_csv


LOGGER = logging.getLogger(__name__)


def load_evaluation_embedding_model(
    model_name: str,
    *,
    allow_download: bool = False,
) -> SentenceTransformer:
    """Load the embedding model for evaluation with offline-first behavior."""

    try:
        return SentenceTransformer(model_name, local_files_only=not allow_download)
    except TypeError:
        return SentenceTransformer(model_name)
    except Exception as exc:
        mode = "download-enabled" if allow_download else "offline"
        raise RuntimeError(
            "Saved-artifact evaluation does not retrain the classifier, but it "
            "must rebuild embedding features with the saved SentenceTransformer "
            f"model ({model_name!r}). Loading failed in {mode} mode. Cache the "
            "model locally during training or rerun with --allow-model-download "
            "when network access is available."
        ) from exc


def evaluate_classifier(
    model: Any,
    x_test: Any,
    y_test: pd.Series,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate a binary classifier and persist core reports."""

    probabilities = get_binary_probabilities(model, x_test)
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities))
        if len(np.unique(y_test)) > 1
        else 0.5,
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, zero_division=0, output_dict=True
        ),
    }

    save_json(metrics, METRICS_REPORT_PATH)
    CLASSIFICATION_REPORT_PATH.write_text(
        classification_report(y_test, predictions, zero_division=0),
        encoding="utf-8",
    )
    LOGGER.info("Evaluation metrics: %s", metrics)
    return metrics


def curve_data(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, list[float]]:
    """Create ROC and precision-recall curve data."""

    if len(np.unique(y_true)) < 2:
        return {
            "roc_fpr": [0.0, 1.0],
            "roc_tpr": [0.0, 1.0],
            "roc_thresholds": [1.0, 0.0],
            "precision": [float(np.mean(y_true)), float(np.mean(y_true))],
            "recall": [1.0, 0.0],
            "pr_thresholds": [0.5],
        }

    fpr, tpr, roc_thresholds = roc_curve(y_true, probabilities)
    precision, recall, pr_thresholds = precision_recall_curve(y_true, probabilities)
    return {
        "roc_fpr": fpr.tolist(),
        "roc_tpr": tpr.tolist(),
        "roc_thresholds": roc_thresholds.tolist(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "pr_thresholds": pr_thresholds.tolist(),
    }


def attach_predictions(
    df: pd.DataFrame,
    probabilities: np.ndarray,
    *,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Attach classifier probabilities and binary predictions to rows."""

    result = df.copy()
    result["mismatch_probability"] = probabilities
    result["predicted_priority_mismatch"] = (probabilities >= threshold).astype(int)
    result["confidence"] = np.maximum(probabilities, 1.0 - probabilities)
    return result


def _has_model_ready_columns(df: pd.DataFrame) -> bool:
    """Return True when a dataframe already contains model-ready SIA columns."""

    required = {
        "clean_text",
        "raw_text",
        "priority_mismatch",
        *CONFIG.features.numeric_features,
        *CONFIG.features.categorical_features,
    }
    return required.issubset(df.columns)


def prepare_evaluation_dataframe(
    source_path: Path,
    *,
    allow_model_download: bool = False,
) -> pd.DataFrame:
    """Load or build an evaluation dataframe without retraining the classifier.

    The preferred input is ``outputs/pseudo_labeled_tickets.csv`` created during
    training. If a raw ticket CSV is supplied instead, preprocessing,
    feature engineering, and pseudo-label generation are run with saved encoders;
    the XGBoost classifier itself is never retrained.
    """

    artifacts = load_model_artifacts()
    df = read_csv(source_path)
    if _has_model_ready_columns(df):
        return df

    processed = preprocess_dataframe(df)
    engineered, _ = engineer_features(
        processed,
        encoders=artifacts["encoders"],
        fit_encoders=False,
    )
    embedding_model = load_evaluation_embedding_model(
        artifacts["embedding_model_name"],
        allow_download=allow_model_download,
    )
    pseudo_labeled, _ = generate_pseudo_labels(engineered, embedding_model=embedding_model)
    return pseudo_labeled


def deterministic_evaluation_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Recreate the deterministic holdout split used by training."""

    if "priority_mismatch" not in df.columns:
        raise ValueError("Evaluation data must contain or be able to produce priority_mismatch.")

    target = df["priority_mismatch"].astype(int)
    if len(df) < 2:
        raise ValueError("At least two rows are required for evaluation metrics.")

    stratify = target if target.nunique() > 1 else None
    _, test_df, _, y_test = train_test_split(
        df,
        target,
        test_size=CONFIG.training.test_size,
        random_state=CONFIG.seed,
        stratify=stratify,
    )
    return test_df, y_test


def evaluate_saved_model(
    source_path: Path = PSEUDO_LABELS_PATH,
    *,
    output_predictions: Path | None = None,
    allow_model_download: bool = False,
) -> dict[str, Any]:
    """Generate evaluation metrics from saved artifacts without retraining.

    This reloads ``model.pkl``, ``tfidf_vectorizer.pkl``, ``label_encoders.pkl``,
    and the embedding model name, reconstructs the deterministic evaluation
    split, writes ``reports/metrics.json`` and
    ``reports/classification_report.txt``, and returns the metric dictionary.
    """

    initialize_runtime()
    artifacts = load_model_artifacts()
    evaluation_df = prepare_evaluation_dataframe(
        source_path,
        allow_model_download=allow_model_download,
    )
    test_df, y_test = deterministic_evaluation_split(evaluation_df)

    embedding_model = load_evaluation_embedding_model(
        artifacts["embedding_model_name"],
        allow_download=allow_model_download,
    )
    embeddings = compute_embeddings(test_df["raw_text"].fillna(""), embedding_model)
    matrix = build_inference_matrix(test_df, artifacts["tfidf"], embeddings)

    metrics = evaluate_classifier(
        artifacts["model"],
        matrix,
        y_test,
        threshold=CONFIG.training.decision_threshold,
    )
    probabilities = get_binary_probabilities(artifacts["model"], matrix)
    curves = curve_data(y_test, probabilities)
    save_json(curves, REPORTS_DIR / "curve_data.json")

    predictions = attach_predictions(
        test_df,
        probabilities,
        threshold=CONFIG.training.decision_threshold,
    )
    write_csv(predictions, output_predictions or OUTPUTS_DIR / "evaluation_predictions.csv")
    LOGGER.info("Saved no-retrain evaluation metrics from %s", source_path)
    return metrics


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for no-retrain evaluation."""

    parser = argparse.ArgumentParser(
        description="Evaluate saved SIA model artifacts without retraining."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PSEUDO_LABELS_PATH,
        help="Evaluation CSV. Defaults to outputs/pseudo_labeled_tickets.csv.",
    )
    parser.add_argument(
        "--output-predictions",
        type=Path,
        default=OUTPUTS_DIR / "evaluation_predictions.csv",
        help="Where to save holdout prediction rows.",
    )
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow downloading the SentenceTransformer model if it is not cached.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for artifact-based evaluation."""

    args = parse_args()
    evaluate_saved_model(
        args.input,
        output_predictions=args.output_predictions,
        allow_model_download=args.allow_model_download,
    )


if __name__ == "__main__":
    main()

