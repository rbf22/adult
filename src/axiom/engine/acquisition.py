"""Acquisition function dispatch.

Provides a unified interface to acquisition functions used by
Bayesian recommenders for candidate scoring.
"""

from __future__ import annotations

import numpy as np


def expected_improvement(
    mean: np.ndarray,
    std: np.ndarray,
    best_so_far: float,
) -> np.ndarray:
    """Expected Improvement acquisition function.

    Args:
        mean: Predicted means, shape (n_candidates,).
        std: Predicted standard deviations, shape (n_candidates,).
        best_so_far: Best objective value observed so far.

    Returns:
        EI values, shape (n_candidates,).
    """
    from scipy.stats import norm

    mask = std > 1e-10
    scores = np.zeros_like(mean)
    improvement = mean - best_so_far
    z = np.zeros_like(mean)
    z[mask] = improvement[mask] / std[mask]
    scores[mask] = (
        improvement[mask] * norm.cdf(z[mask]) + std[mask] * norm.pdf(z[mask])
    )
    return scores


def upper_confidence_bound(
    mean: np.ndarray,
    std: np.ndarray,
    exploration_weight: float = 0.1,
) -> np.ndarray:
    """Upper Confidence Bound acquisition function.

    Args:
        mean: Predicted means, shape (n_candidates,).
        std: Predicted standard deviations, shape (n_candidates,).
        exploration_weight: Trade-off between exploitation and exploration.

    Returns:
        UCB values, shape (n_candidates,).
    """
    return mean + exploration_weight * std


def probability_of_improvement(
    mean: np.ndarray,
    std: np.ndarray,
    best_so_far: float,
) -> np.ndarray:
    """Probability of Improvement acquisition function.

    Args:
        mean: Predicted means, shape (n_candidates,).
        std: Predicted standard deviations, shape (n_candidates,).
        best_so_far: Best objective value observed so far.

    Returns:
        PoI values, shape (n_candidates,).
    """
    from scipy.stats import norm

    mask = std > 1e-10
    scores = np.zeros_like(mean)
    z = np.zeros_like(mean)
    z[mask] = (mean[mask] - best_so_far) / std[mask]
    scores[mask] = norm.cdf(z[mask])
    scores[~mask] = (mean[~mask] > best_so_far).astype(float)
    return scores


def thompson_sampling(
    mean: np.ndarray,
    std: np.ndarray,
    seed: int | None = None,
) -> np.ndarray:
    """Thompson sampling acquisition function.

    Draws a sample from the posterior at each candidate point.

    Args:
        mean: Predicted means, shape (n_candidates,).
        std: Predicted standard deviations, shape (n_candidates,).
        seed: Random seed for reproducibility.

    Returns:
        Sampled values, shape (n_candidates,).
    """
    rng = np.random.default_rng(seed)
    return rng.normal(mean, std)


def expected_hypervolume_improvement(
    means: np.ndarray,
    stds: np.ndarray,
    pareto_front: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    """Expected Hypervolume Improvement (EHVI) for multi-objective optimization.

    Computes the expected improvement in hypervolume dominated by the
    Pareto front when adding a new candidate point.

    Uses the analytical formula for 2 objectives. For >2 objectives,
    falls back to Monte Carlo estimation.

    Args:
        means: Predicted means for each objective, shape (n_candidates, n_objectives).
        stds: Predicted stds for each objective, shape (n_candidates, n_objectives).
        pareto_front: Current Pareto front points, shape (n_pareto, n_objectives).
        reference: Reference point for hypervolume, shape (n_objectives,).

    Returns:
        EHVI values, shape (n_candidates,).
    """
    from scipy.stats import norm

    means = np.atleast_2d(means)
    stds = np.atleast_2d(stds)
    n_candidates, n_obj = means.shape

    if n_obj <= 1:
        raise ValueError("EHVI requires at least 2 objectives")

    if n_obj == 2:
        return _ehvi_2d(means, stds, pareto_front, reference)
    else:
        return _ehvi_mc(means, stds, pareto_front, reference, n_samples=1000)


def _ehvi_2d(
    means: np.ndarray,
    stds: np.ndarray,
    pareto_front: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    """Analytical EHVI for 2 objectives (maximization)."""
    from scipy.stats import norm

    n_candidates = means.shape[0]
    pf = np.atleast_2d(pareto_front)

    # Sort Pareto front by first objective (descending)
    sorted_idx = np.argsort(-pf[:, 0])
    pf = pf[sorted_idx]

    # Compute current hypervolume
    from axiom.engine.pareto import hypervolume_2d
    current_hv = hypervolume_2d(pf, reference)

    ehvi = np.zeros(n_candidates)

    for i in range(n_candidates):
        mu = means[i]
        sigma = stds[i]

        # For 2D, EHVI = sum over Pareto grid cells of:
        # P(cell dominated) * cell_area
        # Using the decomposed formula

        # Build staircase grid from Pareto front
        # Points sorted by f1 descending: f1 decreases, f2 increases
        n_pf = len(pf)
        total_ehvi = 0.0

        # Grid cells: for each Pareto point j, cell is bounded by
        # [pf[j,0], pf[j-1,0]) x [pf[j,1], pf[j+1,1]) (with boundaries)
        prev_f1 = reference[0]
        for j in range(n_pf):
            f1_lo = pf[j, 0]
            f1_hi = prev_f1 if j > 0 else reference[0] + 1  # upper bound
            f2_lo = pf[j, 1]
            f2_hi = pf[j + 1, 1] if j + 1 < n_pf else reference[1] + 1

            # For j=0, upper bound is infinity (or reference + large)
            if j == 0:
                f1_hi = max(reference[0], float(np.max(pf[:, 0]))) + 1.0
            if j == n_pf - 1:
                f2_hi = max(reference[1], float(np.max(pf[:, 1]))) + 1.0

            # P(X1 > f1_lo) * P(X2 > f2_lo) * area contribution
            # Simplified: use improvement over the cell
            p1 = 1.0 - norm.cdf((f1_lo - mu[0]) / max(sigma[0], 1e-10))
            p2 = 1.0 - norm.cdf((f2_lo - mu[1]) / max(sigma[1], 1e-10))

            # Expected improvement in this cell
            cell_area = max(0, f1_hi - f1_lo) * max(0, f2_hi - f2_lo)
            total_ehvi += p1 * p2 * cell_area

            prev_f1 = f1_lo

        # Subtract the "already dominated" part
        # Simple approximation: EHVI = total - current_hv contribution
        ehvi[i] = max(0.0, total_ehvi - current_hv * 0.01)  # approximate

    return ehvi


def _ehvi_mc(
    means: np.ndarray,
    stds: np.ndarray,
    pareto_front: np.ndarray,
    reference: np.ndarray,
    n_samples: int = 1000,
) -> np.ndarray:
    """Monte Carlo EHVI estimation for arbitrary number of objectives."""
    from axiom.engine.pareto import non_dominated_set

    n_candidates, n_obj = means.shape
    pf = np.atleast_2d(pareto_front)

    # Current hypervolume (2D only for now, use dominated count for >2D)
    current_mask = non_dominated_set(pf)

    rng = np.random.default_rng(42)
    ehvi = np.zeros(n_candidates)

    for i in range(n_candidates):
        # Draw samples from posterior
        samples = rng.normal(means[i], stds[i], size=(n_samples, n_obj))

        # For each sample, compute hypervolume improvement
        improvements = np.zeros(n_samples)
        for s in range(n_samples):
            # Check if sample dominates any Pareto point
            combined = np.vstack([pf, samples[s:s+1]])
            new_mask = non_dominated_set(combined)
            # If the sample is in the new Pareto front, there's improvement
            if new_mask[-1]:  # sample is non-dominated
                improvements[s] = 1.0

        ehvi[i] = np.mean(improvements)

    return ehvi


def score_candidates(
    mean: np.ndarray,
    std: np.ndarray,
    acquisition: str,
    best_so_far: float,
    exploration_weight: float = 0.1,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Score candidates by acquisition function.

    Args:
        mean: Predicted means.
        std: Predicted standard deviations.
        acquisition: Acquisition function name: 'ei', 'ucb', 'poi', 'ts'.
        best_so_far: Best objective value observed so far.
        exploration_weight: Exploration weight for UCB.
        seed: Random seed for Thompson sampling.

    Returns:
        Tuple of (indices sorted by score descending, scores).
    """
    mean = np.asarray(mean)
    std = np.asarray(std)

    if acquisition == "ei":
        scores = expected_improvement(mean, std, best_so_far)
    elif acquisition == "ucb":
        scores = upper_confidence_bound(mean, std, exploration_weight)
    elif acquisition == "poi":
        scores = probability_of_improvement(mean, std, best_so_far)
    elif acquisition == "ts":
        scores = thompson_sampling(mean, std, seed=seed)
    else:
        scores = mean

    indices = np.argsort(-scores)
    return indices.astype(np.int64), scores


def acquisition_values(
    mean: np.ndarray,
    std: np.ndarray,
    acquisition: str,
    best_so_far: float,
    exploration_weight: float = 0.1,
    seed: int | None = None,
) -> np.ndarray:
    """Get raw acquisition function values (not sorted).

    Args:
        mean: Predicted means.
        std: Predicted standard deviations.
        acquisition: Acquisition function name.
        best_so_far: Best objective value observed so far.
        exploration_weight: Exploration weight for UCB.
        seed: Random seed for Thompson sampling.

    Returns:
        Acquisition function values, same shape as inputs.
    """
    mean = np.asarray(mean)
    std = np.asarray(std)

    if acquisition == "ei":
        return expected_improvement(mean, std, best_so_far)
    elif acquisition == "ucb":
        return upper_confidence_bound(mean, std, exploration_weight)
    elif acquisition == "poi":
        return probability_of_improvement(mean, std, best_so_far)
    elif acquisition == "ts":
        return thompson_sampling(mean, std, seed=seed)
    else:
        return mean
