"""Model training utilities for the Support Integrity Auditor."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from config import (
    CONFIG,
    CONFIG_PATH,
    EMBEDDING_MODEL_NAME_PATH,
    ENCODERS_PATH,
    FEATURE_NAMES_PATH,
    MODEL_PATH,
    TFIDF_PATH,
    THRESHOLD_PATH,
)
from feature_engineering import get_metadata_feature_frame
from pseudo_labeling import compute_embeddings, load_embedding_model
from utils import load_joblib, save_joblib, save_json


LOGGER = logging.getLogger(__name__)


@dataclass
class FeatureBundle:
    """Container for train/test modeling matrices."""

    x_train: sparse.csr_matrix
    x_test: sparse.csr_matrix
    y_train: pd.Series
    y_test: pd.Series
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    tfidf: TfidfVectorizer
    train_embeddings: np.ndarray
    test_embeddings: np.ndarray
    feature_names: list[str]


def build_tfidf_vectorizer() -> TfidfVectorizer:
    """Create the configured TF-IDF vectorizer."""

    return TfidfVectorizer(
        max_features=CONFIG.features.tfidf_max_features,
        ngram_range=CONFIG.features.tfidf_ngram_range,
        min_df=CONFIG.features.tfidf_min_df,
        max_df=CONFIG.features.tfidf_max_df,
        sublinear_tf=True,
        strip_accents="unicode",
    )


def combine_feature_blocks(
    tfidf_matrix: sparse.csr_matrix,
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
) -> sparse.csr_matrix:
    """Combine TF-IDF, dense embeddings, and engineered metadata."""

    embedding_matrix = sparse.csr_matrix(embeddings)
    metadata_matrix = sparse.csr_matrix(metadata.to_numpy(dtype=float))
    return sparse.hstack([tfidf_matrix, embedding_matrix, metadata_matrix], format="csr")


def make_feature_names(tfidf: TfidfVectorizer, embedding_dim: int) -> list[str]:
    """Create stable feature names for mixed feature blocks."""

    tfidf_names = [f"tfidf::{name}" for name in tfidf.get_feature_names_out()]
    embedding_names = [f"embedding::{idx}" for idx in range(embedding_dim)]
    metadata_names = [
        f"metadata::{name}"
        for name in CONFIG.features.numeric_features + CONFIG.features.categorical_features
    ]
    return tfidf_names + embedding_names + metadata_names


def create_feature_bundle(
    df: pd.DataFrame,
    embeddings: np.ndarray | None = None,
) -> FeatureBundle:
    """Split data and construct model-ready feature matrices."""

    target = df["priority_mismatch"].astype(int)
    train_df, test_df, y_train, y_test = train_test_split(
        df,
        target,
        test_size=CONFIG.training.test_size,
        random_state=CONFIG.seed,
        stratify=target if target.nunique() > 1 else None,
    )

    tfidf = build_tfidf_vectorizer()
    x_train_tfidf = tfidf.fit_transform(train_df["clean_text"].fillna(""))
    x_test_tfidf = tfidf.transform(test_df["clean_text"].fillna(""))

    if embeddings is None:
        embedding_model = load_embedding_model()
        train_embeddings = compute_embeddings(train_df["raw_text"].fillna(""), embedding_model)
        test_embeddings = compute_embeddings(test_df["raw_text"].fillna(""), embedding_model)
    else:
        train_embeddings = embeddings[train_df.index.to_numpy()]
        test_embeddings = embeddings[test_df.index.to_numpy()]

    train_metadata = get_metadata_feature_frame(train_df)
    test_metadata = get_metadata_feature_frame(test_df)
    x_train = combine_feature_blocks(x_train_tfidf, train_embeddings, train_metadata)
    x_test = combine_feature_blocks(x_test_tfidf, test_embeddings, test_metadata)
    feature_names = make_feature_names(tfidf, train_embeddings.shape[1])

    return FeatureBundle(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        train_df=train_df,
        test_df=test_df,
        tfidf=tfidf,
        train_embeddings=train_embeddings,
        test_embeddings=test_embeddings,
        feature_names=feature_names,
    )


def make_xgboost_classifier(params: dict[str, Any] | None = None) -> XGBClassifier:
    """Instantiate the single supported classifier."""

    base_params: dict[str, Any] = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": CONFIG.seed,
        "n_jobs": -1,
    }
    if params:
        base_params.update(params)
    return XGBClassifier(**base_params)


def _suggest_xgb_params(trial: optuna.Trial) -> dict[str, Any]:
    """Suggest compact XGBoost hyperparameters."""

    search = CONFIG.xgboost_search
    return {
        "n_estimators": trial.suggest_int(
            "n_estimators", search.n_estimators_min, search.n_estimators_max
        ),
        "max_depth": trial.suggest_int(
            "max_depth", search.max_depth_min, search.max_depth_max
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate",
            search.learning_rate_min,
            search.learning_rate_max,
            log=True,
        ),
        "subsample": trial.suggest_float(
            "subsample", search.subsample_min, search.subsample_max
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree",
            search.colsample_bytree_min,
            search.colsample_bytree_max,
        ),
        "reg_alpha": trial.suggest_float(
            "reg_alpha", search.reg_alpha_min, search.reg_alpha_max
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda", search.reg_lambda_min, search.reg_lambda_max
        ),
        "min_child_weight": trial.suggest_int(
            "min_child_weight",
            search.min_child_weight_min,
            search.min_child_weight_max,
        ),
    }


def _smote_resample(x_train: sparse.csr_matrix, y_train: pd.Series) -> tuple[Any, Any]:
    """Apply SMOTE with safe neighbor selection."""

    class_counts = y_train.value_counts()
    if len(class_counts) < 2 or class_counts.min() < 2:
        LOGGER.warning("Skipping SMOTE because one class has fewer than 2 samples.")
        return x_train, y_train
    k_neighbors = min(CONFIG.training.smote_k_neighbors, int(class_counts.min()) - 1)
    smote = SMOTE(random_state=CONFIG.seed, k_neighbors=max(k_neighbors, 1))
    return smote.fit_resample(x_train, y_train)


def tune_xgboost(x_train: sparse.csr_matrix, y_train: pd.Series) -> dict[str, Any]:
    """Tune XGBoost hyperparameters with Stratified CV and Optuna."""

    if y_train.nunique() < 2:
        raise ValueError("Cannot train mismatch classifier with only one target class.")

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_xgb_params(trial)
        splitter = StratifiedKFold(
            n_splits=min(CONFIG.training.n_splits, y_train.value_counts().min()),
            shuffle=True,
            random_state=CONFIG.seed,
        )
        scores: list[float] = []
        for train_idx, valid_idx in splitter.split(x_train, y_train):
            x_fold_train = x_train[train_idx]
            y_fold_train = y_train.iloc[train_idx]
            x_fold_valid = x_train[valid_idx]
            y_fold_valid = y_train.iloc[valid_idx]
            x_resampled, y_resampled = _smote_resample(x_fold_train, y_fold_train)
            model = make_xgboost_classifier(params)
            model.fit(x_resampled, y_resampled)
            probabilities = model.predict_proba(x_fold_valid)[:, 1]
            predictions = (probabilities >= CONFIG.training.decision_threshold).astype(int)
            macro_f1 = f1_score(y_fold_valid, predictions, average="macro", zero_division=0)
            try:
                auc = roc_auc_score(y_fold_valid, probabilities)
            except ValueError:
                auc = 0.5
            scores.append(0.75 * macro_f1 + 0.25 * auc)
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=CONFIG.seed),
    )
    study.optimize(
        objective,
        n_trials=CONFIG.training.optuna_trials,
        timeout=CONFIG.training.optuna_timeout_seconds,
        show_progress_bar=False,
    )
    LOGGER.info("Best Optuna score %.4f with params %s", study.best_value, study.best_params)
    return dict(study.best_params)


def train_final_model(
    feature_bundle: FeatureBundle,
    params: dict[str, Any],
) -> XGBClassifier:
    """Train the final XGBoost classifier using SMOTE-balanced training data."""

    x_resampled, y_resampled = _smote_resample(feature_bundle.x_train, feature_bundle.y_train)
    model = make_xgboost_classifier(params)
    model.fit(x_resampled, y_resampled)
    return model


def save_model_artifacts(
    model: XGBClassifier,
    tfidf: TfidfVectorizer,
    encoders: dict[str, Any],
    feature_names: list[str],
    *,
    model_path: Path = MODEL_PATH,
) -> None:
    """Save all required model artifacts."""

    save_joblib(model, model_path)
    save_joblib(tfidf, TFIDF_PATH)
    save_joblib(encoders, ENCODERS_PATH)
    CONFIG.save(CONFIG_PATH)
    EMBEDDING_MODEL_NAME_PATH.write_text(CONFIG.features.embedding_model_name, encoding="utf-8")
    save_json(feature_names, FEATURE_NAMES_PATH)
    save_json({"decision_threshold": CONFIG.training.decision_threshold}, THRESHOLD_PATH)


def load_model_artifacts() -> dict[str, Any]:
    """Load saved model artifacts for inference."""

    return {
        "model": load_joblib(MODEL_PATH),
        "tfidf": load_joblib(TFIDF_PATH),
        "encoders": load_joblib(ENCODERS_PATH),
        "config": json.loads(CONFIG_PATH.read_text(encoding="utf-8")),
        "embedding_model_name": EMBEDDING_MODEL_NAME_PATH.read_text(encoding="utf-8").strip(),
        "feature_names": json.loads(FEATURE_NAMES_PATH.read_text(encoding="utf-8")),
    }


def build_inference_matrix(
    df: pd.DataFrame,
    tfidf: TfidfVectorizer,
    embeddings: np.ndarray,
) -> sparse.csr_matrix:
    """Create model-ready matrix for inference rows."""

    tfidf_matrix = tfidf.transform(df["clean_text"].fillna(""))
    metadata = get_metadata_feature_frame(df)
    return combine_feature_blocks(tfidf_matrix, embeddings, metadata)

