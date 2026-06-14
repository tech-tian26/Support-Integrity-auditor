"""Pseudo-label generation for priority mismatch detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from config import ABLATION_REPORT_PATH, CONFIG
from utils import (
    contains_any,
    keyword_count,
    mismatch_type_from_delta,
    score_to_severity,
    severity_delta,
    write_csv,
)


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SignalWeights:
    """Weights used for fusing pseudo-label severity signals."""

    rule: float
    semantic: float
    resolution: float


def load_embedding_model(model_name: str | None = None) -> SentenceTransformer:
    """Load the configured sentence-transformer model."""

    name = model_name or CONFIG.features.embedding_model_name
    LOGGER.info("Loading embedding model: %s", name)
    return SentenceTransformer(name)


def compute_embeddings(
    texts: list[str] | pd.Series,
    model: SentenceTransformer,
    *,
    batch_size: int | None = None,
) -> np.ndarray:
    """Generate normalized sentence embeddings."""

    return model.encode(
        list(texts),
        batch_size=batch_size or CONFIG.features.embedding_batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
    )


def compute_rule_score(text: str) -> float:
    """Compute deterministic rule-based severity score in [0, 1]."""

    pseudo = CONFIG.pseudo_labeling
    critical_hits = keyword_count(text, pseudo.critical_keywords)
    high_hits = keyword_count(text, pseudo.high_keywords)
    medium_hits = keyword_count(text, pseudo.medium_keywords)

    score = 0.0
    score += min(critical_hits, 3) * 0.30
    score += min(high_hits, 4) * 0.16
    score += min(medium_hits, 5) * 0.07

    if contains_any(text, ("security breach", "data breach", "compromised")):
        score += 0.20
    if contains_any(text, ("system down", "production down", "outage")):
        score += 0.18
    if contains_any(text, ("payment failed", "payment failure", "checkout failed")):
        score += 0.15
    if contains_any(text, ("cannot login", "locked out", "cannot access")):
        score += 0.12
    if contains_any(text, ("refund", "chargeback")):
        score += 0.08

    return float(np.clip(score, 0.0, 1.0))


def compute_semantic_scores(
    texts: pd.Series,
    model: SentenceTransformer,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute urgency similarity against severity prototype embeddings."""

    text_embeddings = compute_embeddings(texts.fillna("").astype(str).tolist(), model)
    prototype_embeddings = compute_embeddings(
        list(CONFIG.pseudo_labeling.prototype_urgent_tickets), model
    )
    similarities = cosine_similarity(text_embeddings, prototype_embeddings)
    max_similarity = similarities.max(axis=1)

    min_sim = float(max_similarity.min())
    max_sim = float(max_similarity.max())
    if np.isclose(max_sim, min_sim):
        semantic_scores = np.full_like(max_similarity, 0.5, dtype=float)
    else:
        semantic_scores = (max_similarity - min_sim) / (max_sim - min_sim)
    return semantic_scores.astype(float), text_embeddings


def compute_resolution_scores(df: pd.DataFrame) -> np.ndarray:
    """Normalize resolution time into an indirect severity score."""

    values = pd.to_numeric(
        df[CONFIG.text_columns.resolution_time], errors="coerce"
    ).fillna(0.0)
    if values.nunique(dropna=True) <= 1:
        return np.zeros(len(values), dtype=float)
    clipped = values.clip(upper=values.quantile(0.95))
    return ((clipped - clipped.min()) / (clipped.max() - clipped.min())).to_numpy(float)


def fuse_scores(
    rule_scores: np.ndarray,
    semantic_scores: np.ndarray,
    resolution_scores: np.ndarray,
    weights: SignalWeights,
) -> np.ndarray:
    """Fuse normalized signal scores with supplied weights."""

    return np.clip(
        rule_scores * weights.rule
        + semantic_scores * weights.semantic
        + resolution_scores * weights.resolution,
        0.0,
        1.0,
    )


def _label_from_scores(
    df: pd.DataFrame,
    final_scores: np.ndarray,
    prefix: str,
) -> pd.DataFrame:
    """Attach severity and mismatch labels from final scores."""

    result = df.copy()
    severity_col = f"{prefix}_severity"
    mismatch_col = f"{prefix}_priority_mismatch"
    delta_col = f"{prefix}_severity_delta"
    type_col = f"{prefix}_mismatch_type"

    result[f"{prefix}_score"] = final_scores
    result[severity_col] = [score_to_severity(score) for score in final_scores]
    result[delta_col] = [
        severity_delta(predicted, assigned)
        for predicted, assigned in zip(
            result[severity_col], result["assigned_priority_normalized"]
        )
    ]
    result[mismatch_col] = (result[delta_col] != 0).astype(int)
    result[type_col] = result[delta_col].apply(mismatch_type_from_delta)
    return result


def generate_pseudo_labels(
    df: pd.DataFrame,
    *,
    embedding_model: SentenceTransformer | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate deterministic pseudo labels without using assigned priority for severity."""

    model = embedding_model or load_embedding_model()
    result = df.copy()
    text = result["raw_text"].fillna(result["clean_text"]).astype(str)

    rule_scores = text.apply(compute_rule_score).to_numpy(float)
    semantic_scores, embeddings = compute_semantic_scores(text, model)
    resolution_scores = compute_resolution_scores(result)

    weights = SignalWeights(
        rule=CONFIG.pseudo_labeling.rule_weight,
        semantic=CONFIG.pseudo_labeling.semantic_weight,
        resolution=CONFIG.pseudo_labeling.resolution_weight,
    )
    final_scores = fuse_scores(rule_scores, semantic_scores, resolution_scores, weights)

    result["rule_score"] = rule_scores
    result["semantic_score"] = semantic_scores
    result["resolution_score"] = resolution_scores
    result["predicted_severity_score"] = final_scores
    result["predicted_severity"] = [score_to_severity(score) for score in final_scores]
    result["predicted_priority"] = result["predicted_severity"]
    result["severity_delta"] = [
        severity_delta(predicted, assigned)
        for predicted, assigned in zip(
            result["predicted_severity"], result["assigned_priority_normalized"]
        )
    ]
    result["priority_mismatch"] = (result["severity_delta"] != 0).astype(int)
    result["mismatch_type"] = result["severity_delta"].apply(mismatch_type_from_delta)
    result["pseudo_label_confidence"] = np.maximum(final_scores, 1.0 - final_scores)

    return result, embeddings


def run_ablation_study(df: pd.DataFrame) -> pd.DataFrame:
    """Compare pseudo-label outputs for signal combinations."""

    required = {"rule_score", "semantic_score", "resolution_score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing ablation score columns: {', '.join(sorted(missing))}")

    scenarios: dict[str, SignalWeights] = {
        "Rules Only": SignalWeights(1.0, 0.0, 0.0),
        "Semantic Only": SignalWeights(0.0, 1.0, 0.0),
        "Rules + Semantic": SignalWeights(0.5, 0.5, 0.0),
        "Rules + Resolution": SignalWeights(0.67, 0.0, 0.33),
        "Semantic + Resolution": SignalWeights(0.0, 0.67, 0.33),
        "All Signals": SignalWeights(
            CONFIG.pseudo_labeling.rule_weight,
            CONFIG.pseudo_labeling.semantic_weight,
            CONFIG.pseudo_labeling.resolution_weight,
        ),
    }

    records: list[dict[str, Any]] = []
    for name, weights in scenarios.items():
        scores = fuse_scores(
            df["rule_score"].to_numpy(float),
            df["semantic_score"].to_numpy(float),
            df["resolution_score"].to_numpy(float),
            weights,
        )
        temp = _label_from_scores(df, scores, "ablation")
        mismatch_rate = float(temp["ablation_priority_mismatch"].mean())
        hidden_crisis_rate = float(
            (temp["ablation_mismatch_type"] == CONFIG.labels.hidden_crisis_label).mean()
        )
        false_alarm_rate = float(
            (temp["ablation_mismatch_type"] == CONFIG.labels.false_alarm_label).mean()
        )
        severity_entropy = float(
            temp["ablation_severity"].value_counts(normalize=True)
            .pipe(lambda values: -(values * np.log2(values + 1e-12)).sum())
        )
        records.append(
            {
                "Strategy": name,
                "Rule Weight": weights.rule,
                "Semantic Weight": weights.semantic,
                "Resolution Weight": weights.resolution,
                "Mismatch Rate": mismatch_rate,
                "Hidden Crisis Rate": hidden_crisis_rate,
                "False Alarm Rate": false_alarm_rate,
                "Severity Entropy": severity_entropy,
            }
        )

    report = pd.DataFrame(records)
    save_ablation_markdown(report)
    return report


def save_ablation_markdown(report: pd.DataFrame) -> None:
    """Persist ablation comparison as markdown with rationale."""

    ABLATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    markdown = [
        "# Pseudo-Label Signal Ablation Study",
        "",
        report.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Final Strategy Rationale",
        "",
        "The final system uses all three independent signals with weights "
        "40% rules, 40% semantic similarity, and 20% resolution time. Rules "
        "capture high-precision operational indicators, semantic similarity "
        "captures paraphrased urgency that keyword rules miss, and resolution "
        "time adds an indirect operational impact signal without using assigned "
        "priority. This balances explainability and generalization while keeping "
        "the pseudo-labeling process deterministic and lightweight.",
        "",
    ]
    ABLATION_REPORT_PATH.write_text("\n".join(markdown), encoding="utf-8")
    LOGGER.info("Saved ablation report to %s", ABLATION_REPORT_PATH)


def save_pseudo_labeled_data(df: pd.DataFrame, path) -> None:
    """Save pseudo-labeled data to disk."""

    write_csv(df, path)

