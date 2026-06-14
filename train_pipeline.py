"""End-to-end training pipeline for Support Integrity Auditor."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from adversarial_testing import create_adversarial_tickets, save_adversarial_results
from config import (
    ADVERSARIAL_RESULTS_PATH,
    CONFIG,
    PROCESSED_DATA_PATH,
    PSEUDO_LABELS_PATH,
    RAW_DATA_PATH,
    initialize_runtime,
)
from dossier_generator import generate_dossiers
from evaluation import attach_predictions, curve_data, evaluate_classifier
from explainability import generate_explainability_report
from feature_engineering import engineer_features
from model import (
    create_feature_bundle,
    save_model_artifacts,
    train_final_model,
    tune_xgboost,
)
from predict import predict_dataframe
from preprocessing import preprocess_dataframe
from pseudo_labeling import generate_pseudo_labels, load_embedding_model, run_ablation_study
from utils import get_binary_probabilities, read_csv, write_csv


LOGGER = logging.getLogger(__name__)


def train_pipeline(input_path: Path = RAW_DATA_PATH) -> dict[str, object]:
    """Run full training, evaluation, explainability, and adversarial testing."""

    initialize_runtime()
    LOGGER.info("Reading dataset from %s", input_path)
    raw_df = read_csv(input_path)

    LOGGER.info("Preprocessing %d rows", len(raw_df))
    processed = preprocess_dataframe(raw_df)
    engineered, encoders = engineer_features(processed, fit_encoders=True)
    write_csv(engineered, PROCESSED_DATA_PATH)

    LOGGER.info("Generating pseudo labels")
    embedding_model = load_embedding_model(CONFIG.features.embedding_model_name)
    pseudo_labeled, embeddings = generate_pseudo_labels(
        engineered, embedding_model=embedding_model
    )
    write_csv(pseudo_labeled, PSEUDO_LABELS_PATH)
    ablation = run_ablation_study(pseudo_labeled)

    LOGGER.info("Building feature bundle")
    feature_bundle = create_feature_bundle(pseudo_labeled, embeddings)

    LOGGER.info("Tuning XGBoost")
    best_params = tune_xgboost(feature_bundle.x_train, feature_bundle.y_train)
    model = train_final_model(feature_bundle, best_params)
    save_model_artifacts(
        model,
        feature_bundle.tfidf,
        encoders,
        feature_bundle.feature_names,
    )

    LOGGER.info("Evaluating classifier")
    metrics = evaluate_classifier(
        model,
        feature_bundle.x_test,
        feature_bundle.y_test,
        threshold=CONFIG.training.decision_threshold,
    )
    probabilities = get_binary_probabilities(model, feature_bundle.x_test)
    test_predictions = attach_predictions(
        feature_bundle.test_df,
        probabilities,
        threshold=CONFIG.training.decision_threshold,
    )
    curves = curve_data(feature_bundle.y_test, probabilities)

    LOGGER.info("Generating SHAP explanations")
    shap_report = generate_explainability_report(
        model, feature_bundle.x_test, feature_bundle.feature_names
    )

    LOGGER.info("Generating evidence dossiers")
    generate_dossiers(test_predictions)

    LOGGER.info("Running adversarial test suite")
    adversarial = create_adversarial_tickets()
    adversarial_predictions = predict_dataframe(adversarial, include_dossiers=False)
    if "adversarial_case" in adversarial.columns:
        adversarial_predictions["adversarial_case"] = adversarial["adversarial_case"]
    save_adversarial_results(adversarial_predictions)

    LOGGER.info("Training pipeline complete")
    return {
        "metrics": metrics,
        "curves": curves,
        "ablation": ablation,
        "shap_report": shap_report,
        "adversarial_results_path": ADVERSARIAL_RESULTS_PATH,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Train Support Integrity Auditor.")
    parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DATA_PATH,
        help="Input CSV path. Defaults to data/tickets.csv.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""

    args = parse_args()
    train_pipeline(args.input)


if __name__ == "__main__":
    main()

