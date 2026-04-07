"""Tests for evaluation and visualization utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import compare_models, evaluate_predictions
from src.visualize import plot_anomaly_scatter, plot_roc_curve, plot_tsne


def test_evaluate_predictions_exposes_expected_metrics() -> None:
    """Evaluation should return precision, recall, f1, and roc_auc metrics."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])

    metrics = evaluate_predictions(y_true, y_pred)

    assert set(metrics.keys()) == {"precision", "recall", "f1", "roc_auc"}
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0


def test_compare_models_selects_highest_f1() -> None:
    """Model comparison should identify the highest-F1 model as best."""
    summary = compare_models(
        {
            "IsolationForest": {"f1": 0.72, "precision": 0.8, "recall": 0.66},
            "DBSCAN": {"f1": 0.61, "precision": 0.74, "recall": 0.52},
        }
    )

    assert summary["best_model"] == "IsolationForest"
    assert summary["ranking"][0]["model"] == "IsolationForest"


def test_visualization_functions_save_files(tmp_path: Path) -> None:
    """All plotting helpers should save figures to disk."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame(rng.normal(size=(40, 3)), columns=["V1", "V2", "V3"])
    y_pred = np.zeros(40, dtype=int)
    y_pred[-3:] = 1

    scatter_path = plot_anomaly_scatter(df, y_pred, tmp_path / "scatter.png")
    tsne_path = plot_tsne(df, y_pred, tmp_path / "tsne.png", random_state=42)
    roc_path = plot_roc_curve(
        y_true=np.array([0, 0, 1, 1]),
        y_score=np.array([0.1, 0.4, 0.6, 0.9]),
        output_path=tmp_path / "roc.png",
    )

    assert scatter_path.exists()
    assert tsne_path.exists()
    assert roc_path.exists()
