"""Tests for model utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.model import (
    build_dbscan,
    build_isolation_forest,
    fit_predict_dbscan,
    fit_predict_isolation_forest,
    tune_isolation_forest_contamination,
)


def _write_test_config(tmp_path: Path) -> Path:
    """Write minimal model config for tests."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "data:",
                "  raw_path: data/raw/creditcard.csv",
                "  processed_path: data/processed/creditcard_scaled.csv",
                "model:",
                "  random_state: 42",
                "  isolation_forest:",
                "    contamination: 0.1",
                "    n_estimators: 10",
                "    max_samples: auto",
                "  dbscan:",
                "    eps: 0.5",
                "    min_samples: 3",
                "evaluation:",
                "  test_size: 0.2",
                "  threshold: 0.5",
                "logging:",
                "  level: INFO",
                "  format: '%(asctime)s - %(name)s - %(levelname)s - %(message)s'",
            ]
        ),
        encoding="utf-8",
    )
    return config_path


def _sample_df() -> pd.DataFrame:
    """Create synthetic dataframe for anomaly modeling tests."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 3))
    y = np.zeros(40, dtype=int)
    y[-2:] = 1
    return pd.DataFrame({"V1": x[:, 0], "V2": x[:, 1], "V3": x[:, 2], "Class": y})


def test_build_models_from_config(tmp_path: Path) -> None:
    """Model builders should honor configured hyperparameters."""
    config_path = _write_test_config(tmp_path)

    iforest = build_isolation_forest(config_path)
    dbscan = build_dbscan(config_path)

    assert iforest.contamination == 0.1
    assert iforest.n_estimators == 10
    assert dbscan.eps == 0.5
    assert dbscan.min_samples == 3


def test_fit_predict_helpers_return_binary_output(tmp_path: Path) -> None:
    """Predict helpers should emit binary anomaly labels."""
    config_path = _write_test_config(tmp_path)
    df = _sample_df()

    y_if = fit_predict_isolation_forest(df, config_path)
    y_db = fit_predict_dbscan(df, config_path)

    assert set(np.unique(y_if)).issubset({0, 1})
    assert set(np.unique(y_db)).issubset({0, 1})
    assert len(y_if) == len(df)
    assert len(y_db) == len(df)


def test_tune_contamination_returns_best_and_map() -> None:
    """Tuning should return a valid best value and a complete count map."""
    df = _sample_df()
    candidates = [0.05, 0.1, 0.2]

    best, counts = tune_isolation_forest_contamination(df, candidates)

    assert best in candidates
    assert set(counts.keys()) == set(candidates)
    assert all(value >= 0 for value in counts.values())
