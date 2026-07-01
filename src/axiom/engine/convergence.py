"""Convergence detection for Bayesian optimization.

Monitors optimization progress and detects when the BO process
has converged — i.e., when further iterations are unlikely to
yield significant improvements.

Strategies:
- **Best-value plateau**: Stop when best value hasn't improved
  by more than `tol` for `patience` consecutive iterations.
- **Improvement ratio**: Stop when the ratio of recent improvement
  to total improvement falls below a threshold.
- **Surrogate uncertainty**: Stop when the surrogate's predictive
  uncertainty at recommended points is consistently low.
"""

from __future__ import annotations

import numpy as np
from collections import deque


class ConvergenceDetector:
    """Detect convergence of a BO campaign.

    Tracks best-value history and surrogate uncertainty to determine
    when optimization has plateaued.

    Args:
        method: Detection method: 'plateau', 'improvement_ratio', or 'uncertainty'.
        patience: Number of iterations without improvement before declaring convergence.
        tol: Minimum improvement threshold to reset patience counter.
        window: Window size for rolling statistics.
        min_iterations: Minimum iterations before convergence can be declared.
        uncertainty_threshold: Max mean uncertainty (as fraction of y range) for convergence.
    """

    def __init__(
        self,
        method: str = "plateau",
        patience: int = 5,
        tol: float = 1e-4,
        window: int = 10,
        min_iterations: int = 10,
        uncertainty_threshold: float = 0.05,
    ) -> None:
        self.method = method
        self.patience = patience
        self.tol = tol
        self.window = window
        self.min_iterations = min_iterations
        self.uncertainty_threshold = uncertainty_threshold

        self._best_history: list[float] = []
        self._uncertainty_history: list[float] = []
        self._converged = False
        self._stagnation_count = 0

    def update(
        self,
        best_value: float | None,
        uncertainty: float | None = None,
    ) -> bool:
        """Update the detector with the latest iteration's results.

        Args:
            best_value: Best objective value found so far.
            uncertainty: Mean predictive uncertainty at recommended points
                (optional, used for 'uncertainty' method).

        Returns:
            True if convergence is detected, False otherwise.
        """
        if best_value is not None:
            self._best_history.append(best_value)

        if uncertainty is not None:
            self._uncertainty_history.append(uncertainty)

        if len(self._best_history) < self.min_iterations:
            return False

        if self.method == "plateau":
            return self._check_plateau()
        elif self.method == "improvement_ratio":
            return self._check_improvement_ratio()
        elif self.method == "uncertainty":
            return self._check_uncertainty()
        else:
            return self._check_plateau()

    def _check_plateau(self) -> bool:
        """Check if best value has plateaued."""
        if len(self._best_history) < 2:
            return False

        current_best = self._best_history[-1]
        previous_best = self._best_history[-2]

        if abs(current_best - previous_best) < self.tol:
            self._stagnation_count += 1
        else:
            self._stagnation_count = 0

        if self._stagnation_count >= self.patience:
            self._converged = True
            return True

        return False

    def _check_improvement_ratio(self) -> bool:
        """Check if recent improvement ratio is too small."""
        if len(self._best_history) < self.window + 1:
            return False

        recent = self._best_history[-self.window:]
        total_range = abs(self._best_history[-1] - self._best_history[0])

        if total_range < self.tol:
            self._converged = True
            return True

        recent_improvement = abs(recent[-1] - recent[0])
        ratio = recent_improvement / (total_range + 1e-10)

        if ratio < self.tol:
            self._converged = True
            return True

        return False

    def _check_uncertainty(self) -> bool:
        """Check if surrogate uncertainty is consistently low."""
        if len(self._uncertainty_history) < self.window:
            return False

        recent_uncertainty = self._uncertainty_history[-self.window:]

        # Normalize by the range of best values
        y_range = abs(self._best_history[-1] - self._best_history[0]) if len(self._best_history) > 1 else 1.0
        if y_range < 1e-10:
            y_range = 1.0

        mean_uncertainty = np.mean(recent_uncertainty) / y_range

        if mean_uncertainty < self.uncertainty_threshold:
            self._converged = True
            return True

        return False

    @property
    def is_converged(self) -> bool:
        """Whether convergence has been detected."""
        return self._converged

    @property
    def stagnation_count(self) -> int:
        """Number of consecutive iterations without improvement."""
        return self._stagnation_count

    @property
    def history(self) -> list[float]:
        """Best value history."""
        return list(self._best_history)

    def reset(self) -> None:
        """Reset the detector state."""
        self._best_history.clear()
        self._uncertainty_history.clear()
        self._converged = False
        self._stagnation_count = 0


def check_convergence(
    best_values: list[float],
    method: str = "plateau",
    patience: int = 5,
    tol: float = 1e-4,
    min_iterations: int = 10,
) -> bool:
    """One-shot convergence check on a history of best values.

    Args:
        best_values: List of best values over iterations.
        method: Detection method: 'plateau' or 'improvement_ratio'.
        patience: Iterations without improvement (for 'plateau').
        tol: Minimum improvement threshold.
        min_iterations: Minimum iterations required.

    Returns:
        True if converged, False otherwise.
    """
    if len(best_values) < min_iterations:
        return False

    if method == "plateau":
        # Check last `patience` iterations for improvement
        recent = best_values[-(patience + 1):]
        if len(recent) < patience + 1:
            return False
        improvements = [abs(recent[i + 1] - recent[i]) for i in range(len(recent) - 1)]
        return all(imp < tol for imp in improvements)

    elif method == "improvement_ratio":
        if len(best_values) < 2:
            return False
        total_range = abs(best_values[-1] - best_values[0])
        if total_range < tol:
            return True
        recent_improvement = abs(best_values[-1] - best_values[-min(len(best_values), patience)])
        ratio = recent_improvement / (total_range + 1e-10)
        return ratio < tol

    return False
