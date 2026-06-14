"""Inference API and CLI for Support Integrity Auditor."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from config import CONFIG, PREDICTIONS_PATH, initialize_runtime
from dossier_generator import generate_dossiers
from feature_engineering import engineer_features
from model import build_inference_matrix, load_model_artifacts
from preprocessing import preprocess_dataframe
from pseudo_labeling import generate_pseudo_labels, load_embedding_model
from utils import get_binary_probabilities, read_csv, write_csv


LOGGER = logging.getLogger(__name__)


def predict_dataframe(df: pd.DataFrame, *, include_dossiers: bool = True) -> pd.DataFrame:
    """Predict priority mismatches for a dataframe of raw tickets."""

    artifacts = load_model_artifacts()
    processed = preprocess_dataframe(df)
    engineered, _ = engineer_features(
        processed, encoders=artifacts["encoders"], fit_encoders=False
    )
    embedding_model = load_embedding_model(artifacts["embedding_model_name"])
    pseudo_labeled, embeddings = generate_pseudo_labels(
        engineered, embedding_model=embedding_model
    )
    matrix = build_inference_matrix(pseudo_labeled, artifacts["tfidf"], embeddings)
    probabilities = get_binary_probabilities(artifacts["model"], matrix)
    predictions = (probabilities >= CONFIG.training.decision_threshold).astype(int)

    result = pseudo_labeled.copy()
    result["mismatch_probability"] = probabilities
    result["predicted_priority_mismatch"] = predictions
    result["priority_mismatch"] = predictions
    result["confidence"] = result[["mismatch_probability"]].assign(
        inverse=1.0 - result["mismatch_probability"]
    ).max(axis=1)

    if include_dossiers:
        generate_dossiers(result)
    return result


def predict_single(ticket: dict[str, Any]) -> dict[str, Any]:
    """Predict one ticket and return a JSON-serializable record."""

    result = predict_dataframe(pd.DataFrame([ticket]), include_dossiers=True)
    return result.iloc[0].replace({pd.NA: None}).to_dict()


def run_batch_prediction(input_path: Path, output_path: Path = PREDICTIONS_PATH) -> pd.DataFrame:
    """Run batch prediction from a CSV file."""

    df = read_csv(input_path)
    predictions = predict_dataframe(df, include_dossiers=True)
    write_csv(predictions, output_path)
    return predictions


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Run Support Integrity Auditor inference.")
    parser.add_argument("--input", type=Path, required=True, help="Input ticket CSV path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PREDICTIONS_PATH,
        help="Output prediction CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""

    initialize_runtime()
    args = parse_args()
    predictions = run_batch_prediction(args.input, args.output)
    LOGGER.info("Generated %d predictions at %s", len(predictions), args.output)


if __name__ == "__main__":
    main()

