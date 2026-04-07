"""Visualization helpers for anomaly detection outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.metrics import RocCurveDisplay

from src.utils import ensure_parent_dir


def _feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Extract feature columns, dropping Class when present."""
    return df.drop(columns=["Class"]) if "Class" in df.columns else df


def plot_anomaly_scatter(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Plot a simple 2D anomaly scatter from the first two feature columns.

    Args:
        df: Input dataframe.
        y_pred: Binary anomaly predictions.
        output_path: Figure output path.

    Returns:
        Saved figure path.
    """
    features = _feature_frame(df)
    if features.shape[1] < 2:
        raise ValueError("At least two feature columns are required for scatter plot")

    output = ensure_parent_dir(output_path)
    plt.figure(figsize=(8, 6))
    plt.scatter(features.iloc[:, 0], features.iloc[:, 1], c=y_pred, cmap="coolwarm", s=10)
    plt.title("Anomaly Scatter (First Two Features)")
    plt.xlabel(features.columns[0])
    plt.ylabel(features.columns[1])
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()
    return output


def plot_tsne(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    output_path: str | Path,
    random_state: int = 42,
) -> Path:
    """Create a t-SNE visualization and save to disk.

    Args:
        df: Input dataframe.
        y_pred: Binary anomaly predictions.
        output_path: Figure output path.
        random_state: Random seed.

    Returns:
        Saved figure path.
    """
    features = _feature_frame(df)
    if len(features) < 3:
        raise ValueError("At least 3 rows are required for t-SNE visualization")

    perplexity = max(2, min(30, len(features) - 1))
    tsne = TSNE(
        n_components=2,
        random_state=random_state,
        init="pca",
        perplexity=perplexity,
    )
    embedding = tsne.fit_transform(features)

    output = ensure_parent_dir(output_path)
    plt.figure(figsize=(8, 6))
    plt.scatter(embedding[:, 0], embedding[:, 1], c=y_pred, cmap="coolwarm", s=10)
    plt.title("t-SNE Projection of Transactions")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()
    return output


def plot_roc_curve(y_true: np.ndarray, y_score: np.ndarray, output_path: str | Path) -> Path:
    """Plot and save ROC curve.

    Args:
        y_true: Ground truth labels.
        y_score: Predicted scores or probabilities.
        output_path: Figure output path.

    Returns:
        Saved figure path.
    """
    output = ensure_parent_dir(output_path)
    fig, ax = plt.subplots(figsize=(8, 6))
    RocCurveDisplay.from_predictions(y_true=y_true, y_pred=y_score, ax=ax)
    ax.set_title("ROC Curve")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output
