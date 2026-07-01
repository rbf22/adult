"""Active learning mode for pure exploration.

In active learning, the goal is to select experiments that maximize
information gain about the underlying function, without a specific
optimization target. This is useful for:
- Exploring an unknown system before defining an objective
- Building a surrogate model that is accurate across the entire space
- Identifying regions of interest for subsequent optimization
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from axiom.engine.surrogate import SurrogateProtocol
    from axiom.models.campaign import Measurement
    from axiom.models.searchspace import SearchSpaceConfig


def uncertainty_sampling(
    surrogate: SurrogateProtocol,
    candidate_matrix: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """Select candidates with highest predictive uncertainty.

    This maximizes information gain about the underlying function.

    Args:
        surrogate: Fitted surrogate model.
        candidate_matrix: Candidate points, shape (n_candidates, n_features).
        n_samples: Number of samples to select.

    Returns:
        Indices of selected candidates.
    """
    mean, std = surrogate.predict(candidate_matrix)
    indices = np.argsort(-std)[:n_samples]
    return indices.astype(np.int64)


def query_by_committee(
    surrogates: list[SurrogateProtocol],
    candidate_matrix: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """Select candidates with highest disagreement among surrogate committee.

    Args:
        surrogates: List of fitted surrogate models (the committee).
        candidate_matrix: Candidate points.
        n_samples: Number of samples to select.

    Returns:
        Indices of selected candidates.
    """
    predictions = []
    for s in surrogates:
        mean, _ = s.predict(candidate_matrix)
        predictions.append(mean)

    predictions = np.array(predictions)
    disagreement = predictions.std(axis=0)
    indices = np.argsort(-disagreement)[:n_samples]
    return indices.astype(np.int64)


def expected_information_gain(
    surrogate: SurrogateProtocol,
    candidate_matrix: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """Select candidates that maximize expected information gain.

    Uses predictive variance as a proxy for information gain.

    Args:
        surrogate: Fitted surrogate model.
        candidate_matrix: Candidate points.
        n_samples: Number of samples to select.

    Returns:
        Indices of selected candidates.
    """
    mean, std = surrogate.predict(candidate_matrix)
    # Information gain ~ log(1 + variance) for Gaussian
    info_gain = np.log(1.0 + std**2)
    indices = np.argsort(-info_gain)[:n_samples]
    return indices.astype(np.int64)


def stratified_uncertainty(
    surrogate: SurrogateProtocol,
    candidate_matrix: np.ndarray,
    n_samples: int,
    n_strata: int = 5,
) -> np.ndarray:
    """Select candidates using stratified uncertainty sampling.

    Divides the candidate space into strata and selects the most
    uncertain point from each stratum, ensuring coverage.

    Args:
        surrogate: Fitted surrogate model.
        candidate_matrix: Candidate points.
        n_samples: Number of samples to select.
        n_strata: Number of strata for space partitioning.

    Returns:
        Indices of selected candidates.
    """
    mean, std = surrogate.predict(candidate_matrix)

    # Partition into strata using the mean predictions
    sorted_indices = np.argsort(mean)
    stratum_size = len(sorted_indices) // n_strata

    selected = []
    samples_per_stratum = max(1, n_samples // n_strata)

    for s in range(n_strata):
        start = s * stratum_size
        end = (s + 1) * stratum_size if s < n_strata - 1 else len(sorted_indices)
        stratum_indices = sorted_indices[start:end]
        stratum_std = std[stratum_indices]
        top_local = np.argsort(-stratum_std)[:samples_per_stratum]
        selected.extend(stratum_indices[top_local].tolist())
        if len(selected) >= n_samples:
            break

    return np.array(selected[:n_samples], dtype=np.int64)
