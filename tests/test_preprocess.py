"""Tests for preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.preprocess import run_preprocessing, scale_features


def test_scale_features_preserves_class_column() -> None:
    """Scaling keeps class labels and centers numeric features."""
    df = pd.DataFrame(
        {
            "V1": [1.0, 2.0, 3.0],
            "V2": [10.0, 20.0, 30.0],
            "Class": [0, 1, 0],
        }
    )

    scaled_df, _ = scale_features(df)

    assert list(scaled_df.columns) == ["V1", "V2", "Class"]
    assert scaled_df["Class"].tolist() == [0, 1, 0]
    assert abs(float(scaled_df["V1"].mean())) < 1e-10


def test_run_preprocessing_writes_processed_csv(tmp_path: Path) -> None:
    """End-to-end preprocessing writes output CSV from config paths."""
    raw_dir = tmp_path / "data" / "raw"
    processed_dir = tmp_path / "data" / "processed"
    raw_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)

    raw_path = raw_dir / "creditcard.csv"
    processed_path = processed_dir / "creditcard_scaled.csv"
    pd.DataFrame(
        {
            "V1": [0.1, -0.2, 0.5],
            "V2": [1.2, 0.4, -1.5],
            "Class": [0, 1, 0],
        }
    ).to_csv(raw_path, index=False)

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "data:",
                f"  raw_path: {raw_path.as_posix()}",
                f"  processed_path: {processed_path.as_posix()}",
                "model:",
                "  random_state: 42",
                "  isolation_forest:",
                "    contamination: 0.002",
                "    n_estimators: 100",
                "    max_samples: auto",
                "  dbscan:",
                "    eps: 0.5",
                "    min_samples: 5",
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

    output_path = run_preprocessing(config_path)

    assert output_path.exists()
    output_df = pd.read_csv(output_path)
    assert output_df.shape == (3, 3)
