"""Pareto front and non-dominated set identification.

Utilities for multi-objective optimization: identifying non-dominated
solutions, computing Pareto fronts, and hypervolume indicators.
"""

from __future__ import annotations

import numpy as np


def is_dominated(point: np.ndarray, others: np.ndarray) -> bool:
    """Check if a point is dominated by any of the others.

    A point is dominated if there exists another point that is at least as
    good in all objectives and strictly better in at least one.

    Args:
        point: Objective values, shape (n_objectives,).
        others: Other points' objective values, shape (n_points, n_objectives).

    Returns:
        True if the point is dominated.
    """
    if others.ndim == 1:
        others = others.reshape(1, -1)
    at_least_as_good = np.all(others >= point, axis=1)
    better_in_one = np.any(others > point, axis=1)
    return np.any(at_least_as_good & better_in_one)


def non_dominated_set(points: np.ndarray) -> np.ndarray:
    """Find the non-dominated (Pareto-optimal) set.

    Args:
        points: Objective values, shape (n_points, n_objectives).
            Assumes maximization in all objectives.

    Returns:
        Boolean mask, True for non-dominated points.
    """
    points = np.asarray(points)
    if points.ndim == 1:
        points = points.reshape(1, -1)
    n = len(points)
    mask = np.ones(n, dtype=bool)

    for i in range(n):
        if not mask[i]:
            continue
        others = np.delete(points, i, axis=0)
        other_mask = np.ones(n, dtype=bool)
        other_mask[i] = False
        dominated_indices = np.where(
            np.all(others >= points[i], axis=1) & np.any(others > points[i], axis=1)
        )[0]
        for j in dominated_indices:
            actual_idx = np.where(other_mask)[0][j] if len(dominated_indices) > 0 else j
            mask[actual_idx] = False

    # Simpler, more reliable approach
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        if not mask[i]:
            continue
        for j in range(n):
            if i == j or not mask[j]:
                continue
            if np.all(points[j] >= points[i]) and np.any(points[j] > points[i]):
                mask[i] = False
                break

    return mask


def pareto_front(points: np.ndarray) -> np.ndarray:
    """Return the Pareto-optimal points.

    Args:
        points: Objective values, shape (n_points, n_objectives).

    Returns:
        The non-dominated subset of points.
    """
    points = np.asarray(points)
    mask = non_dominated_set(points)
    return points[mask]


def hypervolume_2d(points: np.ndarray, reference: np.ndarray) -> float:
    """Compute the 2D hypervolume indicator.

    Args:
        points: Objective values (non-dominated), shape (n_points, 2).
        reference: Reference point, shape (2,).

    Returns:
        Hypervolume value.
    """
    points = np.asarray(points)
    reference = np.asarray(reference)

    if len(points) == 0:
        return 0.0

    # Filter points that dominate the reference (strictly better in at least one dim)
    valid = np.all(points >= reference, axis=1) & np.any(points > reference, axis=1)
    points = points[valid]

    if len(points) == 0:
        return 0.0

    # Sort by first objective (descending)
    sorted_indices = np.argsort(-points[:, 0])
    points = points[sorted_indices]

    # Compute area using the staircase method
    hv = 0.0
    prev_y = reference[1]
    for i in range(len(points)):
        hv += (points[i, 0] - reference[0]) * (points[i, 1] - prev_y)
        prev_y = points[i, 1]

    return hv
