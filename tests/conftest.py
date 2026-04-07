"""Pytest configuration for local import resolution."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# matplotlib<->pyparsing compatibility emits a deprecation warning in dependency code.
# Keep project warnings strict while ignoring this third-party known noise.
try:
    from pyparsing import warnings as pyparsing_warnings

    warnings.filterwarnings(
        "ignore",
        category=pyparsing_warnings.PyparsingDeprecationWarning,
        message=r".*parseString.*deprecated.*",
    )
    warnings.filterwarnings(
        "ignore",
        category=pyparsing_warnings.PyparsingDeprecationWarning,
        message=r".*resetCache.*deprecated.*",
    )
    warnings.filterwarnings(
        "ignore",
        category=pyparsing_warnings.PyparsingDeprecationWarning,
        message=r".*enablePackrat.*deprecated.*",
    )
except Exception:
    pass
