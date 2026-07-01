"""Lazy import of Rust extension with pure Python fallback implementations."""

from __future__ import annotations

import math
import numpy as np
from typing import Any

try:
    from axiom._rust import SearchSpace as RustSearchSpace
    from axiom._rust import GPRegressor as RustGPRegressor
    from axiom._rust import py_score_candidates as rust_score_candidates

    RUST_AVAILABLE = True
except ImportError:
    RUST_AVAILABLE = False

    # Pure Python fallback implementations

    class RustSearchSpace:
        """Pure Python fallback for the Rust SearchSpace."""

        def __init__(self, parameters: list[dict], constraints: list[dict] | None = None):
            self._parameters = parameters
            self._constraints = constraints or []

        @property
        def n_discrete_candidates(self) -> int:
            disc = [
                p for p in self._parameters
                if p.get("kind") in ("categorical", "numerical_discrete", "encoded", "task")
            ]
            if not disc:
                return 1
            total = 1
            for p in disc:
                total *= len(p.get("values", []))
            return total

        @property
        def parameter_names(self) -> list[str]:
            return [p["name"] for p in self._parameters]

        def enumerate(self) -> list[dict[str, str]]:
            """Enumerate discrete candidates as list of dicts."""
            disc = [
                p for p in self._parameters
                if p.get("kind") in ("categorical", "numerical_discrete", "encoded", "task")
            ]
            if not disc:
                return [{}]

            result: list[dict[str, str]] = [{}]
            for param in disc:
                new_result = []
                for existing in result:
                    for val in param.get("values", []):
                        candidate = dict(existing)
                        candidate[param["name"]] = str(val)
                        new_result.append(candidate)
                result = new_result

            # Filter by constraints (simplified)
            return result

        def enumerate_matrix(self) -> list[list[float]]:
            """Enumerate discrete candidates as a flat float matrix."""
            candidates = self.enumerate()
            disc = [
                p for p in self._parameters
                if p.get("kind") in ("categorical", "numerical_discrete", "encoded", "task")
            ]
            matrix = []
            for candidate in candidates:
                row = []
                for param in disc:
                    val_str = candidate.get(param["name"], "")
                    values = param.get("values", [])
                    try:
                        idx = values.index(val_str) if values else 0
                    except ValueError:
                        idx = 0
                    row.append(float(idx))
                matrix.append(row)
            return matrix

    class RustGPRegressor:
        """Pure Python fallback for the Rust GPRegressor using scipy."""

        def __init__(
            self,
            kernel: str = "matern_5_2",
            length_scale: float = 1.0,
            variance: float = 1.0,
            noise: float = 1e-6,
            normalize: bool = True,
        ):
            self.kernel_name = kernel
            self.length_scale = length_scale
            self.variance = variance
            self.noise = noise
            self.normalize = normalize
            self._x_train: np.ndarray | None = None
            self._y_train: np.ndarray | None = None
            self._x_mean: np.ndarray | None = None
            self._x_std: np.ndarray | None = None
            self._y_mean: float = 0.0
            self._y_std: float = 1.0
            self._l_chol: np.ndarray | None = None
            self._alpha: np.ndarray | None = None

        def _kernel(self, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
            """Compute kernel matrix."""
            from scipy.spatial.distance import cdist

            dists = cdist(x1, x2, "sqeuclidean")
            sq_l = self.length_scale ** 2

            if self.kernel_name == "rbf":
                return self.variance * np.exp(-dists / (2.0 * sq_l))
            elif self.kernel_name in ("matern_3_2", "matern32"):
                dists_sqrt = np.sqrt(dists)
                arg = np.sqrt(3) * dists_sqrt / self.length_scale
                return self.variance * (1.0 + arg) * np.exp(-arg)
            else:  # matern_5_2
                dists_sqrt = np.sqrt(dists)
                arg = np.sqrt(5) * dists_sqrt / self.length_scale
                return self.variance * (1.0 + arg + 5.0 * dists / (3.0 * sq_l)) * np.exp(-arg)

        def fit(self, x: np.ndarray, y: np.ndarray) -> None:
            from scipy.linalg import cho_factor, cho_solve

            x = np.atleast_2d(x)
            if x.ndim == 1:
                x = x.reshape(-1, 1)
            y = np.atleast_1d(y).ravel()

            if self.normalize:
                self._x_mean = x.mean(axis=0)
                self._x_std = x.std(axis=0)
                self._x_std[self._x_std < 1e-10] = 1.0
                self._y_mean = y.mean()
                self._y_std = y.std()
                if self._y_std < 1e-10:
                    self._y_std = 1.0
                x = (x - self._x_mean) / self._x_std
                y = (y - self._y_mean) / self._y_std

            k = self._kernel(x, x) + self.noise * np.eye(len(x))
            self._l_chol, low = cho_factor(k, lower=True)
            self._alpha = cho_solve((self._l_chol, low), y)
            self._x_train = x
            self._y_train = y

        def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            from scipy.linalg import cho_solve

            x = np.atleast_2d(x)
            if x.ndim == 1:
                x = x.reshape(-1, 1)

            if self.normalize:
                x = (x - self._x_mean) / self._x_std

            k_star = self._kernel(self._x_train, x)
            mean = k_star.T @ self._alpha

            v = cho_solve((self._l_chol, True), k_star)
            k_star_star = self._kernel(x, x)
            var = np.maximum(np.diag(k_star_star) - np.sum(v ** 2, axis=0), 0.0)

            if self.normalize:
                mean = mean * self._y_std + self._y_mean
                var = var * (self._y_std ** 2)

            return mean, np.sqrt(var)

        @property
        def log_marginal_likelihood(self) -> float | None:
            if self._l_chol is None:
                return None
            n = len(self._y_train)
            log_det = 2.0 * np.sum(np.log(np.diag(self._l_chol)))
            quad = self._y_train @ self._alpha
            return -0.5 * (quad + log_det + n * np.log(2.0 * np.pi))

    def rust_score_candidates(
        predictions: np.ndarray,
        uncertainties: np.ndarray,
        acquisition: str,
        best_so_far: float,
        exploration_weight: float = 0.1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pure Python fallback for candidate scoring."""
        predictions = np.asarray(predictions)
        uncertainties = np.asarray(uncertainties)

        if acquisition == "ei":
            from scipy.stats import norm

            mask = uncertainties > 1e-10
            scores = np.zeros_like(predictions)
            improvement = predictions - best_so_far
            z = np.zeros_like(predictions)
            z[mask] = improvement[mask] / uncertainties[mask]
            scores[mask] = (
                improvement[mask] * norm.cdf(z[mask])
                + uncertainties[mask] * norm.pdf(z[mask])
            )
        elif acquisition == "ucb":
            scores = predictions + exploration_weight * uncertainties
        elif acquisition == "poi":
            from scipy.stats import norm

            mask = uncertainties > 1e-10
            scores = np.zeros_like(predictions)
            z = np.zeros_like(predictions)
            z[mask] = (predictions[mask] - best_so_far) / uncertainties[mask]
            scores[mask] = norm.cdf(z[mask])
            scores[~mask] = (predictions[~mask] > best_so_far).astype(float)
        else:
            scores = predictions

        indices = np.argsort(-scores)
        return indices.astype(np.int64), scores
