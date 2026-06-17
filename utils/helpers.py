"""
utils/helpers.py
----------------
Shared utility functions: logging setup, directory creation, formatting helpers.
"""

import logging
import sys
from pathlib import Path

import sys
import os

# Ensure root project is on sys.path when this module is imported standalone
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import LOG_LEVEL, LOG_FORMAT


def get_logger(name: str) -> logging.Logger:
    """
    Create and return a named logger with a consistent format.

    Args:
        name: Usually __name__ of the calling module.

    Returns:
        Configured Logger instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))
    return logger


def ensure_dir(path: Path) -> Path:
    """
    Create directory (and parents) if it does not exist.

    Args:
        path: Directory path to create.

    Returns:
        The same path object.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def format_prediction_result(
    category: str,
    confidence: float,
    label_map: dict[int, str] | None = None,
) -> str:
    """
    Format the ML prediction result as a human-readable string.

    Args:
        category:   Predicted performance category label.
        confidence: Model confidence (0.0 – 1.0).
        label_map:  Optional mapping for display (unused but kept for extensibility).

    Returns:
        Formatted string.
    """
    bar_filled = int(confidence * 20)
    bar = "█" * bar_filled + "░" * (20 - bar_filled)
    return (
        f"\n{'─'*40}\n"
        f"  Performance Category : {category}\n"
        f"  Confidence           : {confidence * 100:.1f}%\n"
        f"  [{bar}]\n"
        f"{'─'*40}\n"
    )


def validate_student_input(data: dict) -> tuple[bool, str]:
    """
    Validate raw student input values before passing to the ML pipeline.

    Args:
        data: Dictionary of feature_name -> raw value.

    Returns:
        (is_valid, error_message) — error_message is empty when valid.
    """
    rules: dict[str, tuple[float, float]] = {
        "attendance": (0.0, 100.0),
        "study_hours": (0.0, 24.0),
        "previous_marks": (0.0, 100.0),
        "internal_marks": (0.0, 50.0),
        "assignment_completion": (0.0, 100.0),
        "sleep_hours": (0.0, 24.0),
        "internet_usage": (0.0, 24.0),
    }

    for field, (lo, hi) in rules.items():
        val = data.get(field)
        if val is None:
            return False, f"Missing field: '{field}'"
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return False, f"'{field}' must be a number, got: {val!r}"
        if not (lo <= fval <= hi):
            return False, f"'{field}' must be between {lo} and {hi}, got {fval}"

    return True, ""
