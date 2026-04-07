"""Evaluation utilities for anomaly detection models."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute key binary-classification metrics for anomaly detection.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Dictionary with precision, recall, f1, and roc_auc values.
    """
    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    if np.unique(y_true).size == 2:
        metrics["roc_auc"] = roc_auc_score(y_true, y_pred)
    else:
        metrics["roc_auc"] = float("nan")

    return metrics


def compare_models(results: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Rank models by F1 score and return best model summary.

    Args:
        results: Mapping model name to metrics dictionary.

    Returns:
        Summary with best model and full sorted ranking.
    """
    if not results:
        raise ValueError("results must not be empty")

    ranking = sorted(
        results.items(),
        key=lambda item: item[1].get("f1", float("-inf")),
        reverse=True,
    )

    return {
        "best_model": ranking[0][0],
        "ranking": [{"model": model_name, "metrics": metrics} for model_name, metrics in ranking],
    }
