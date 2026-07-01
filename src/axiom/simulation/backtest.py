"""Backtesting and simulation utilities.

Simulate campaigns on historical data or synthetic functions to
benchmark different configurations and recommender strategies.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from axiom.engine.campaign import Campaign
from axiom.models.campaign import CampaignConfig


def backtest(
    config: CampaignConfig,
    objective_function: Callable[[dict[str, float | int | str]], dict[str, float]],
    n_iterations: int = 10,
    batch_size: int = 1,
) -> dict:
    """Run a backtest simulation on a synthetic objective function.

    Args:
        config: Campaign configuration to test.
        objective_function: Function that takes parameter dict and returns
            target dict (e.g. {"yield": 42.0}).
        n_iterations: Number of recommend-measure cycles.
        batch_size: Experiments per iteration.

    Returns:
        Dictionary with simulation results:
        - best_values: Best value at each iteration.
        - all_measurements: All measurements collected.
        - recommendations: Recommendations at each iteration.
    """
    campaign = Campaign(config)

    best_values = []
    all_measurements: list[dict] = []
    recommendations: list[list[dict]] = []

    for _ in range(n_iterations):
        recs = campaign.recommend(batch_size=batch_size)
        recommendations.append(recs)

        measurements = []
        for rec in recs:
            targets = objective_function(rec)
            measurement = dict(rec)
            measurement.update(targets)
            measurements.append(measurement)
            all_measurements.append(measurement)

        campaign.add_measurements(measurements)
        best_values.append(campaign.best_value)

    return {
        "best_values": best_values,
        "all_measurements": all_measurements,
        "recommendations": recommendations,
        "final_best": campaign.best_value,
        "final_best_params": campaign.best_params,
        "n_iterations": n_iterations,
        "n_measurements": len(all_measurements),
    }


def compare_configs(
    configs: dict[str, CampaignConfig],
    objective_function: Callable[[dict[str, float | int | str]], dict[str, float]],
    n_iterations: int = 10,
    batch_size: int = 1,
    n_repeats: int = 1,
    seed: int | None = None,
) -> dict:
    """Compare multiple campaign configurations on the same objective.

    Args:
        configs: Named campaign configurations to compare.
        objective_function: Synthetic objective function.
        n_iterations: Iterations per run.
        batch_size: Experiments per iteration.
        n_repeats: Number of repeated runs (for stochastic configs).
        seed: Random seed for reproducibility.

    Returns:
        Dictionary mapping config names to lists of backtest results.
    """
    if seed is not None:
        np.random.seed(seed)

    results: dict[str, list[dict]] = {}
    for name, config in configs.items():
        results[name] = []
        for repeat in range(n_repeats):
            result = backtest(config, objective_function, n_iterations, batch_size)
            results[name].append(result)

    return results


def add_measurement_noise(
    measurements: list[dict[str, float | int | str]],
    target_name: str,
    noise_std: float = 0.0,
    seed: int | None = None,
) -> list[dict[str, float | int | str]]:
    """Add Gaussian noise to target measurements.

    Args:
        measurements: List of measurement dicts.
        target_name: Name of the target to add noise to.
        noise_std: Standard deviation of Gaussian noise.
        seed: Random seed.

    Returns:
        New list of measurements with noisy targets.
    """
    if noise_std <= 0:
        return measurements

    rng = np.random.default_rng(seed)
    noisy = []
    for m in measurements:
        m_copy = dict(m)
        if target_name in m_copy:
            m_copy[target_name] = float(m_copy[target_name]) + rng.normal(0, noise_std)
        noisy.append(m_copy)
    return noisy
