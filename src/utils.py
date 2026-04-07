"""Utility helpers for configuration and path management."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML configuration from disk.

    Args:
        config_path: Path to a YAML config file.

    Returns:
        Parsed YAML config dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the YAML file is empty.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not config:
        raise ValueError(f"Config file is empty: {path}")

    return config


def ensure_parent_dir(path: str | Path) -> Path:
    """Ensure the parent directory for a file path exists.

    Args:
        path: Target file path.

    Returns:
        Resolved Path for the given target.
    """
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved
