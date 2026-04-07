"""Model training and inference for anomaly detection algorithms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest

from src.utils import load_config


def _feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Extract feature columns, dropping Class when present."""
    return df.drop(columns=["Class"]) if "Class" in df.columns else df


def build_isolation_forest(config_path: str | Path = "config.yaml") -> IsolationForest:
    """Create Isolation Forest model from configuration.

    Args:
        config_path: Path to YAML configuration.

    Returns:
        Configured IsolationForest estimator.
    """
    config = load_config(config_path)
    model_cfg = config["model"]
    if_cfg = model_cfg["isolation_forest"]

    return IsolationForest(
        n_estimators=if_cfg["n_estimators"],
        contamination=if_cfg["contamination"],
        max_samples=if_cfg["max_samples"],
        random_state=model_cfg["random_state"],
        n_jobs=-1,
    )


def fit_predict_isolation_forest(
    df: pd.DataFrame,
    config_path: str | Path = "config.yaml",
) -> np.ndarray:
    """Fit Isolation Forest and return binary anomaly predictions.

    Args:
        df: Input dataframe.
        config_path: Path to YAML configuration.

    Returns:
        Binary array where 1 means anomaly and 0 means normal.
    """
    x = _feature_frame(df)
    model = build_isolation_forest(config_path)
    raw_pred = model.fit_predict(x)
    return np.where(raw_pred == -1, 1, 0)


def tune_isolation_forest_contamination(
    df: pd.DataFrame,
    contamination_values: list[float],
    random_state: int = 42,
) -> tuple[float, dict[float, int]]:
    """Tune contamination by comparing anomaly counts across candidates.

    Args:
        df: Input dataframe.
        contamination_values: Candidate contamination values.
        random_state: Random seed.

    Returns:
        Best contamination value and mapping of candidate to anomaly count.
    """
    if not contamination_values:
        raise ValueError("contamination_values must not be empty")

    x = _feature_frame(df)
    count_map: dict[float, int] = {}

    for contamination in contamination_values:
        model = IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        pred = model.fit_predict(x)
        count_map[contamination] = int(np.sum(pred == -1))

    best = max(contamination_values, key=lambda c: (count_map[c], -c))
    return best, count_map


def build_dbscan(config_path: str | Path = "config.yaml") -> DBSCAN:
    """Create DBSCAN model from configuration.

    Args:
        config_path: Path to YAML configuration.

    Returns:
        Configured DBSCAN estimator.
    """
    config = load_config(config_path)
    db_cfg = config["model"]["dbscan"]
    return DBSCAN(eps=db_cfg["eps"], min_samples=db_cfg["min_samples"], n_jobs=-1)


def fit_predict_dbscan(
    df: pd.DataFrame,
    config_path: str | Path = "config.yaml",
) -> np.ndarray:
    """Fit DBSCAN and return binary anomaly predictions.

    Args:
        df: Input dataframe.
        config_path: Path to YAML configuration.

    Returns:
        Binary array where 1 means anomaly and 0 means normal.
    """
    x = _feature_frame(df)
    model = build_dbscan(config_path)
    labels = model.fit_predict(x)
    return np.where(labels == -1, 1, 0)
