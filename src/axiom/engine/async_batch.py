"""Async batch evaluation for parallel experiment execution.

Provides utilities for running recommended experiments in parallel
using asyncio. Supports:
- Async experiment runners with configurable concurrency
- Future-based result collection
- Integration with Campaign's add_measurements
- Timeout handling and error recovery

Example:
    async def my_experiment(params):
        # Simulate expensive experiment
        await asyncio.sleep(1)
        return sum(params.values())

    runner = AsyncBatchRunner(my_experiment, max_concurrency=4)
    results = await runner.run_batch(recommendations)
    campaign.add_measurements(results)
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

logger = logging.getLogger("axiom.async_batch")


@dataclass
class ExperimentResult:
    """Result of a single async experiment.

    Attributes:
        params: Parameter dict for this experiment.
        targets: Dict of target name -> value.
        error: Exception if the experiment failed, None otherwise.
        elapsed: Wall-clock time in seconds.
    """

    params: dict[str, float | int | str]
    targets: dict[str, float] = field(default_factory=dict)
    error: Exception | None = None
    elapsed: float = 0.0

    @property
    def is_success(self) -> bool:
        return self.error is None

    def to_measurement(self) -> dict[str, float | int | str]:
        """Convert to a measurement dict for campaign.add_measurements."""
        return {**self.params, **self.targets}


class AsyncBatchRunner:
    """Run recommended experiments in parallel using asyncio.

    Args:
        experiment_fn: Async callable that takes a params dict and returns
            a dict of target name -> value.
        max_concurrency: Maximum number of parallel experiments.
        timeout: Per-experiment timeout in seconds. None = no timeout.
        max_retries: Number of retries on failure.
        retry_delay: Delay between retries in seconds.
    """

    def __init__(
        self,
        experiment_fn: Callable[[dict], Awaitable[dict[str, float]]],
        max_concurrency: int = 4,
        timeout: float | None = None,
        max_retries: int = 0,
        retry_delay: float = 1.0,
    ) -> None:
        self.experiment_fn = experiment_fn
        self.max_concurrency = max_concurrency
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    async def _run_single(
        self,
        params: dict[str, float | int | str],
        index: int,
    ) -> ExperimentResult:
        """Run a single experiment with timeout and retry logic."""
        import time

        t0 = time.perf_counter()
        last_error = None

        for attempt in range(self.max_retries + 1):
            try:
                if self.timeout is not None:
                    targets = await asyncio.wait_for(
                        self.experiment_fn(params),
                        timeout=self.timeout,
                    )
                else:
                    targets = await self.experiment_fn(params)

                elapsed = time.perf_counter() - t0
                return ExperimentResult(
                    params=params,
                    targets=targets,
                    elapsed=elapsed,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "Experiment %d timed out after %.1fs (attempt %d/%d)",
                    index, self.timeout, attempt + 1, self.max_retries + 1,
                )
                last_error = asyncio.TimeoutError(f"Timeout after {self.timeout}s")
            except Exception as e:
                logger.warning(
                    "Experiment %d failed: %s (attempt %d/%d)",
                    index, e, attempt + 1, self.max_retries + 1,
                )
                last_error = e

            if attempt < self.max_retries:
                await asyncio.sleep(self.retry_delay)

        elapsed = time.perf_counter() - t0
        return ExperimentResult(
            params=params,
            error=last_error,
            elapsed=elapsed,
        )

    async def run_batch(
        self,
        recommendations: list[dict[str, float | int | str]],
    ) -> list[ExperimentResult]:
        """Run a batch of experiments in parallel.

        Args:
            recommendations: List of parameter dicts from campaign.recommend().

        Returns:
            List of ExperimentResult objects (in same order as input).
        """
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def _guarded_run(params, index):
            async with semaphore:
                return await self._run_single(params, index)

        tasks = [
            _guarded_run(params, i)
            for i, params in enumerate(recommendations)
        ]
        results = await asyncio.gather(*tasks)
        return list(results)

    async def run_and_collect(
        self,
        recommendations: list[dict[str, float | int | str]],
        skip_errors: bool = True,
    ) -> list[dict[str, float | int | str]]:
        """Run experiments and return measurement dicts.

        Args:
            recommendations: List of parameter dicts.
            skip_errors: If True, skip failed experiments. If False,
                raise on first error.

        Returns:
            List of measurement dicts (params + targets).

        Raises:
            RuntimeError: If any experiment fails and skip_errors=False.
        """
        results = await self.run_batch(recommendations)
        measurements = []

        for r in results:
            if r.is_success:
                measurements.append(r.to_measurement())
            elif not skip_errors:
                raise RuntimeError(f"Experiment failed: {r.error}") from r.error

        return measurements


async def run_campaign_async(
    campaign,
    experiment_fn: Callable[[dict], Awaitable[dict[str, float]]],
    n_iterations: int = 10,
    batch_size: int = 1,
    max_concurrency: int = 4,
    timeout: float | None = None,
    skip_errors: bool = True,
) -> dict:
    """Run a full BO campaign with async parallel evaluation.

    Args:
        campaign: Campaign object.
        experiment_fn: Async callable(params_dict) -> targets_dict.
        n_iterations: Number of BO iterations.
        batch_size: Recommendations per iteration.
        max_concurrency: Parallel experiments.
        timeout: Per-experiment timeout.
        skip_errors: Skip failed experiments if True.

    Returns:
        Dict with best_value, best_params, history, n_measurements, n_errors.
    """
    runner = AsyncBatchRunner(
        experiment_fn,
        max_concurrency=max_concurrency,
        timeout=timeout,
    )

    history = []
    n_errors = 0

    for iteration in range(n_iterations):
        recs = campaign.recommend(batch_size=batch_size)
        if not recs:
            break

        measurements = await runner.run_and_collect(recs, skip_errors=skip_errors)

        if measurements:
            campaign.add_measurements(measurements)

        n_errors += len(recs) - len(measurements)
        history.append(campaign.state.best_value)

    return {
        "best_value": campaign.state.best_value,
        "best_params": campaign.state.best_params,
        "history": history,
        "n_measurements": len(campaign.state.measurements),
        "n_errors": n_errors,
        "n_iterations": len(history),
    }
