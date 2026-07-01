"""Continuous space sampling and optimization.

Provides sampling strategies (Latin Hypercube, Sobol, random) and
gradient-free optimization for continuous parameters within the
Bayesian optimization loop.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import differential_evolution


def latin_hypercube(
    n_samples: int,
    n_dims: int,
    bounds: list[tuple[float, float]],
    seed: int | None = None,
) -> np.ndarray:
    """Generate Latin Hypercube samples within given bounds.

    Args:
        n_samples: Number of samples.
        n_dims: Number of dimensions.
        bounds: List of (lower, upper) for each dimension.
        seed: Random seed.

    Returns:
        Samples, shape (n_samples, n_dims).
    """
    rng = np.random.default_rng(seed)
    result = np.zeros((n_samples, n_dims))
    for j in range(n_dims):
        perm = rng.permutation(n_samples)
        result[:, j] = (perm + rng.uniform(size=n_samples)) / n_samples

    for j in range(n_dims):
        lo, hi = bounds[j]
        result[:, j] = lo + result[:, j] * (hi - lo)

    return result


def sobol_samples(
    n_samples: int,
    bounds: list[tuple[float, float]],
    seed: int | None = None,
    scramble: bool = True,
) -> np.ndarray:
    """Generate Sobol quasi-random samples.

    Args:
        n_samples: Number of samples.
        bounds: List of (lower, upper) for each dimension.
        seed: Random seed.
        scramble: Whether to use scrambled Sobol.

    Returns:
        Samples, shape (n_samples, n_dims).
    """
    from scipy.stats import qmc

    n_dims = len(bounds)
    sampler = qmc.Sobol(d=n_dims, scramble=scramble, seed=seed)
    raw = sampler.random(n_samples)
    raw = np.atleast_2d(raw)

    result = np.zeros_like(raw)
    for j, (lo, hi) in enumerate(bounds):
        result[:, j] = lo + raw[:, j] * (hi - lo)

    return result


def random_samples(
    n_samples: int,
    bounds: list[tuple[float, float]],
    seed: int | None = None,
) -> np.ndarray:
    """Generate uniform random samples.

    Args:
        n_samples: Number of samples.
        bounds: List of (lower, upper) for each dimension.
        seed: Random seed.

    Returns:
        Samples, shape (n_samples, n_dims).
    """
    rng = np.random.default_rng(seed)
    n_dims = len(bounds)
    result = np.zeros((n_samples, n_dims))
    for j, (lo, hi) in enumerate(bounds):
        result[:, j] = rng.uniform(lo, hi, size=n_samples)
    return result


def sample_continuous(
    n_samples: int,
    bounds: list[tuple[float, float]],
    method: str = "lhs",
    seed: int | None = None,
    constraints=None,
    param_names: list[str] | None = None,
    max_attempts: int = 10,
) -> np.ndarray:
    """Sample continuous space using the specified method.

    Args:
        n_samples: Number of samples.
        bounds: List of (lower, upper) for each dimension.
        method: 'lhs', 'sobol', or 'random'.
        seed: Random seed.
        constraints: Optional list of ConstraintSpec to filter samples.
        param_names: Names for each dimension (required for constraint filtering).
        max_attempts: Max oversampling attempts to satisfy constraints.

    Returns:
        Samples, shape (n_samples, n_dims).
    """
    if constraints is None or param_names is None:
        if method == "sobol":
            return sobol_samples(n_samples, bounds, seed)
        elif method == "random":
            return random_samples(n_samples, bounds, seed)
        else:
            return latin_hypercube(n_samples, len(bounds), bounds, seed)

    # Constraint-aware sampling: oversample, filter, repeat
    collected = []
    current_seed = seed
    for _ in range(max_attempts):
        batch = sample_continuous(
            n_samples * 3,  # oversample
            bounds,
            method,
            current_seed,
        )
        # Convert to candidate dicts and filter
        for row in batch:
            candidate = {name: float(val) for name, val in zip(param_names, row)}
            if all(con.evaluate(candidate) for con in constraints):
                collected.append(row)
                if len(collected) >= n_samples:
                    return np.array(collected[:n_samples])
        current_seed = None  # only seed first batch

    # If we couldn't get enough constrained samples, return what we have
    if collected:
        return np.array(collected)
    # Fallback: return unconstrained samples
    return sample_continuous(n_samples, bounds, method, seed)


def optimize_continuous(
    objective_fn,
    bounds: list[tuple[float, float]],
    n_restarts: int = 5,
    seed: int | None = None,
    constraints=None,
    param_names: list[str] | None = None,
) -> tuple[np.ndarray, float]:
    """Optimize a continuous objective function using differential evolution.

    Args:
        objective_fn: Callable that takes np.ndarray (n_dims,) and returns float.
        bounds: List of (lower, upper) for each dimension.
        n_restarts: Number of restarts (controls population size).
        seed: Random seed.
        constraints: Optional list of ConstraintSpec to enforce.
        param_names: Names for each dimension (required for constraint enforcement).

    Returns:
        Tuple of (best_x, best_value).
    """
    n_dims = len(bounds)
    popsize = max(15, n_restarts * 3)

    if constraints is not None and param_names is not None:
        def neg_objective(x):
            candidate = {name: float(val) for name, val in zip(param_names, x)}
            if not all(con.evaluate(candidate) for con in constraints):
                return 1e10  # penalty for constraint violation
            return -float(objective_fn(np.asarray(x)))
    else:
        def neg_objective(x):
            return -float(objective_fn(np.asarray(x)))

    result = differential_evolution(
        neg_objective,
        bounds=bounds,
        seed=seed,
        maxiter=100,
        popsize=popsize,
        tol=1e-6,
        polish=True,
    )

    return result.x, -result.fun


def continuous_candidate_grid(
    discrete_candidate: dict[str, float | int | str],
    cont_param_names: list[str],
    cont_bounds: list[tuple[float, float]],
    n_samples: int = 50,
    method: str = "lhs",
    seed: int | None = None,
    constraints=None,
) -> list[dict[str, float | int | str]]:
    """Generate a grid of continuous samples around a fixed discrete candidate.

    Args:
        discrete_candidate: Fixed discrete parameter values.
        cont_param_names: Names of continuous parameters.
        cont_bounds: Bounds for each continuous parameter.
        n_samples: Number of continuous samples.
        method: Sampling method: 'lhs', 'sobol', 'random'.
        seed: Random seed.
        constraints: Optional list of ConstraintSpec to filter candidates.

    Returns:
        List of full candidate dicts (discrete + continuous).
    """
    samples = sample_continuous(
        n_samples, cont_bounds, method, seed,
        constraints=constraints, param_names=cont_param_names,
    )
    candidates = []
    for s in samples:
        cand = dict(discrete_candidate)
        for i, name in enumerate(cont_param_names):
            cand[name] = float(s[i])
        # Double-check constraints with full candidate (discrete + continuous)
        if constraints:
            if not all(con.evaluate(cand) for con in constraints):
                continue
        candidates.append(cand)
    return candidates
