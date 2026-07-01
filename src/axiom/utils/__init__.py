"""Utility functions for axiom.

Provides helper functions for validation, seeding, and common operations
used across the axiom codebase.
"""

from __future__ import annotations

import hashlib
import json
import numpy as np
from typing import Any


def ensure_seed(seed: int | None = None) -> int:
    """Convert a possibly-None seed to a valid int seed.

    If seed is None, generates a random seed from the system entropy.
    """
    if seed is None:
        return int(np.random.SeedSequence().entropy % (2**31))
    return int(seed)


def candidate_key(params: dict[str, float | int | str]) -> str:
    """Generate a deterministic hash key for a candidate parameter dict.

    Useful for deduplication and caching.
    """
    sorted_items = sorted(params.items())
    return hashlib.md5(
        json.dumps(sorted_items, sort_keys=True, default=str).encode()
    ).hexdigest()


def format_params(params: dict[str, float | int | str], precision: int = 4) -> str:
    """Format a parameter dict as a readable string.

    Args:
        params: Parameter dict.
        precision: Decimal places for float values.

    Returns:
        Formatted string like "x1=1.2345, x2=3.0000"
    """
    parts = []
    for k, v in sorted(params.items()):
        if isinstance(v, float):
            parts.append(f"{k}={v:.{precision}f}")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def safe_float(value: Any, default: float = 0.0) -> float:
    """Safely convert a value to float, returning default on failure."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def clip_to_bounds(
    x: np.ndarray,
    bounds: list[tuple[float, float]],
) -> np.ndarray:
    """Clip an array to the given bounds element-wise.

    Args:
        x: Array of shape (n_dims,) or (n_samples, n_dims).
        bounds: List of (lower, upper) for each dimension.

    Returns:
        Clipped array with same shape as input.
    """
    lower = np.array([b[0] for b in bounds])
    upper = np.array([b[1] for b in bounds])
    return np.clip(x, lower, upper)


def normalize(
    x: np.ndarray,
    bounds: list[tuple[float, float]],
) -> np.ndarray:
    """Normalize an array to [0, 1] given bounds.

    Args:
        x: Array of shape (n_dims,) or (n_samples, n_dims).
        bounds: List of (lower, upper) for each dimension.

    Returns:
        Normalized array with same shape as input.
    """
    lower = np.array([b[0] for b in bounds])
    upper = np.array([b[1] for b in bounds])
    return (x - lower) / (upper - lower)


def denormalize(
    x: np.ndarray,
    bounds: list[tuple[float, float]],
) -> np.ndarray:
    """Denormalize an array from [0, 1] to original bounds.

    Args:
        x: Normalized array of shape (n_dims,) or (n_samples, n_dims).
        bounds: List of (lower, upper) for each dimension.

    Returns:
        Denormalized array with same shape as input.
    """
    lower = np.array([b[0] for b in bounds])
    upper = np.array([b[1] for b in bounds])
    return x * (upper - lower) + lower


__all__ = [
    "ensure_seed",
    "candidate_key",
    "format_params",
    "safe_float",
    "clip_to_bounds",
    "normalize",
    "denormalize",
]
