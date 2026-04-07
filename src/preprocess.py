"""Data preprocessing pipeline for anomaly detection."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.utils import ensure_parent_dir, load_config

LOGGER = logging.getLogger(__name__)


def setup_logging(config_path: str | Path = "config.yaml") -> None:
    """Configure logging from the project config file.

    Args:
        config_path: Path to YAML configuration.
    """
    config = load_config(config_path)
    logging_config = config.get("logging", {})
    logging.basicConfig(
        level=getattr(logging, logging_config.get("level", "INFO")),
        format=logging_config.get(
            "format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        ),
    )


def load_raw_data(config_path: str | Path = "config.yaml") -> pd.DataFrame:
    """Load raw credit-card transaction data.

    Args:
        config_path: Path to YAML configuration.

    Returns:
        Raw transactions as a DataFrame.
    """
    config = load_config(config_path)
    raw_path = Path(config["data"]["raw_path"])

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")

    df = pd.read_csv(raw_path)
    LOGGER.info("Loaded raw data from %s with shape %s", raw_path, df.shape)
    return df


def scale_features(df: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    """Scale all feature columns while preserving optional Class label.

    Args:
        df: Input DataFrame with features and optional Class column.

    Returns:
        Tuple of scaled DataFrame and fitted StandardScaler.
    """
    feature_columns = [col for col in df.columns if col != "Class"]
    scaler = StandardScaler()

    scaled_values = scaler.fit_transform(df[feature_columns])
    scaled_df = pd.DataFrame(scaled_values, columns=feature_columns, index=df.index)

    if "Class" in df.columns:
        scaled_df["Class"] = df["Class"].values

    LOGGER.info("Scaled %d feature columns", len(feature_columns))
    return scaled_df, scaler


def save_processed_data(df: pd.DataFrame, config_path: str | Path = "config.yaml") -> Path:
    """Save processed data to configured output path.

    Args:
        df: Processed DataFrame.
        config_path: Path to YAML configuration.

    Returns:
        Saved output file path.
    """
    config = load_config(config_path)
    output_path = ensure_parent_dir(config["data"]["processed_path"])
    df.to_csv(output_path, index=False)
    LOGGER.info("Saved processed data to %s with shape %s", output_path, df.shape)
    return output_path


def run_preprocessing(config_path: str | Path = "config.yaml") -> Path:
    """Run end-to-end preprocessing pipeline.

    Args:
        config_path: Path to YAML configuration.

    Returns:
        Output path for the processed CSV file.
    """
    setup_logging(config_path)
    raw_df = load_raw_data(config_path)
    scaled_df, _ = scale_features(raw_df)
    return save_processed_data(scaled_df, config_path)


if __name__ == "__main__":
    run_preprocessing()
