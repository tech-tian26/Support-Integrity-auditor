"""SHAP explainability for Support Integrity Auditor."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import shap

from config import CONFIG, SHAP_GLOBAL_PATH, SHAP_LOCAL_PATH
from utils import save_json


LOGGER = logging.getLogger(__name__)


def _sample_matrix(matrix: Any, sample_size: int) -> Any:
    """Sample rows from a matrix without changing column shape."""

    n_rows = matrix.shape[0]
    if n_rows <= sample_size:
        return matrix
    indices = np.linspace(0, n_rows - 1, sample_size, dtype=int)
    return matrix[indices]


def compute_shap_values(model: Any, matrix: Any, sample_size: int | None = None) -> tuple[Any, Any]:
    """Compute SHAP values for a fitted tree model."""

    size = sample_size or CONFIG.training.shap_sample_size
    sampled = _sample_matrix(matrix, size)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(sampled)
    if isinstance(values, list):
        values = values[-1]
    return values, sampled


def global_feature_importance(
    shap_values: np.ndarray,
    feature_names: list[str],
    *,
    top_n: int = 50,
) -> pd.DataFrame:
    """Create global SHAP feature importance."""

    mean_abs = np.abs(shap_values).mean(axis=0)
    importance = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": mean_abs}
    ).sort_values("mean_abs_shap", ascending=False)
    result = importance.head(top_n).reset_index(drop=True)
    SHAP_GLOBAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(SHAP_GLOBAL_PATH, index=False)
    return result


def local_explanation(
    shap_values: np.ndarray,
    feature_names: list[str],
    row_index: int = 0,
    *,
    top_n: int = 10,
) -> dict[str, Any]:
    """Return top positive and negative SHAP contributions for one row."""

    if shap_values.shape[0] == 0:
        return {"row_index": row_index, "top_positive_features": [], "top_negative_features": []}

    bounded_index = min(max(row_index, 0), shap_values.shape[0] - 1)
    row_values = shap_values[bounded_index]
    pairs = list(zip(feature_names, row_values))
    positive = sorted(pairs, key=lambda item: item[1], reverse=True)[:top_n]
    negative = sorted(pairs, key=lambda item: item[1])[:top_n]
    return {
        "row_index": int(bounded_index),
        "top_positive_features": [
            {"feature": feature, "shap_value": float(value)}
            for feature, value in positive
            if value > 0
        ],
        "top_negative_features": [
            {"feature": feature, "shap_value": float(value)}
            for feature, value in negative
            if value < 0
        ],
    }


def generate_explainability_report(
    model: Any,
    matrix: Any,
    feature_names: list[str],
) -> dict[str, Any]:
    """Generate global and local SHAP reports."""

    shap_values, sampled_matrix = compute_shap_values(model, matrix)
    global_importance = global_feature_importance(shap_values, feature_names)
    local_count = min(CONFIG.training.local_explanation_sample_size, sampled_matrix.shape[0])
    local = [
        local_explanation(shap_values, feature_names, row_index=index)
        for index in range(local_count)
    ]
    report = {
        "global_feature_importance": global_importance.to_dict(orient="records"),
        "local_explanations": local,
    }
    save_json(report, SHAP_LOCAL_PATH)
    return report


def explain_single_prediction(
    model: Any,
    matrix: Any,
    feature_names: list[str],
    *,
    top_n: int = 10,
) -> dict[str, Any]:
    """Generate SHAP explanation for a single prediction matrix."""

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(matrix)
    if isinstance(values, list):
        values = values[-1]
    return local_explanation(values, feature_names, row_index=0, top_n=top_n)

