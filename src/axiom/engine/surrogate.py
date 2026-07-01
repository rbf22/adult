"""Surrogate model protocol and implementations.

A surrogate model approximates the objective function and provides
posterior predictions (mean + uncertainty) used by acquisition functions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from axiom.models.surrogates import SurrogateConfig


class SurrogateProtocol(ABC):
    """Protocol for all surrogate models.

    A surrogate model is fitted on (X, y) training data and provides
    posterior predictions at new points.
    """

    @abstractmethod
    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """Fit the surrogate to training data.

        Args:
            x: Training inputs, shape (n_samples, n_features).
            y: Training targets, shape (n_samples,).
        """
        ...

    @abstractmethod
    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict at new points.

        Args:
            x: Test inputs, shape (n_points, n_features).

        Returns:
            Tuple of (mean, std) each shape (n_points,).
        """
        ...

    @property
    @abstractmethod
    def is_fitted(self) -> bool:
        """Whether the surrogate has been fitted."""
        ...

    @property
    def y_train_transformed(self) -> np.ndarray:
        """Transformed training targets (for acquisition function baseline)."""
        return self._y_train_transformed

    def __init__(self) -> None:
        self._y_train_transformed: np.ndarray = np.array([])


class GPSurrogate(SurrogateProtocol):
    """Gaussian Process surrogate using the Rust-accelerated GP."""

    def __init__(
        self,
        kernel: str = "matern_5_2",
        length_scale: float = 1.0,
        variance: float = 1.0,
        noise: float = 1e-6,
        normalize: bool = True,
    ):
        from axiom.rust.bindings import RustGPRegressor

        self._gp = RustGPRegressor(
            kernel=kernel,
            length_scale=length_scale,
            variance=variance,
            noise=noise,
            normalize=normalize,
        )
        self._fitted = False

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        x = np.atleast_2d(x)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        y = np.atleast_1d(y).ravel()
        self._gp.fit(x, y.reshape(-1, 1))
        self._y_train_transformed = y
        self._fitted = True

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.atleast_2d(x)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        return self._gp.predict(x)

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def log_marginal_likelihood(self) -> float | None:
        return self._gp.log_marginal_likelihood


class RFSurrogate(SurrogateProtocol):
    """Random Forest surrogate using scikit-learn."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        seed: int | None = None,
    ):
        self._n_estimators = n_estimators
        self._max_depth = max_depth
        self._seed = seed
        self._model = None
        self._fitted = False

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        from sklearn.ensemble import RandomForestRegressor

        x = np.atleast_2d(x)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        y = np.atleast_1d(y).ravel()

        self._model = RandomForestRegressor(
            n_estimators=self._n_estimators,
            max_depth=self._max_depth,
            random_state=self._seed,
        )
        self._model.fit(x, y)
        self._y_train_transformed = y
        self._fitted = True

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.atleast_2d(x)
        if x.ndim == 1:
            x = x.reshape(-1, 1)

        mean = self._model.predict(x)

        # Uncertainty from tree predictions
        predictions = np.array([tree.predict(x) for tree in self._model.estimators_])
        std = predictions.std(axis=0)

        return mean, std

    @property
    def is_fitted(self) -> bool:
        return self._fitted


class CustomSurrogate(SurrogateProtocol):
    """Wrapper for user-provided surrogate models.

    The user model must implement `fit(X, y)` and `predict(X)` returning
    (mean, std).
    """

    def __init__(self, model):
        self._model = model
        self._fitted = False

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self._model.fit(x, y)
        self._y_train_transformed = np.atleast_1d(y).ravel()
        self._fitted = True

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        result = self._model.predict(x)
        if isinstance(result, tuple):
            return result
        mean = np.asarray(result)
        std = np.zeros_like(mean)
        return mean, std

    @property
    def is_fitted(self) -> bool:
        return self._fitted


class MultiTargetSurrogate:
    """Manages one surrogate per target for multi-objective optimization.

    Each target gets its own surrogate model. Predictions return
    per-target means and stds stacked as columns.
    """

    def __init__(self, surrogate_factory=None):
        """Initialize.

        Args:
            surrogate_factory: Callable that creates a fresh SurrogateProtocol.
                Defaults to GPSurrogate.
        """
        self._factory = surrogate_factory or GPSurrogate
        self._surrogates: list[SurrogateProtocol] = []
        self._target_names: list[str] = []
        self._fitted = False

    def fit_multi(
        self,
        x: np.ndarray,
        y_dict: dict[str, np.ndarray],
    ) -> None:
        """Fit a separate surrogate for each target.

        Args:
            x: Training inputs, shape (n_samples, n_features).
            y_dict: Mapping from target name to training targets.
        """
        self._target_names = list(y_dict.keys())
        self._surrogates = []
        for name in self._target_names:
            y = y_dict[name]
            mask = ~np.isnan(y)
            if mask.sum() < 2:
                self._surrogates.append(None)
                continue
            surr = self._factory()
            surr.fit(x[mask], y[mask])
            self._surrogates.append(surr)
        self._fitted = True

    def predict_multi(
        self,
        x: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict all targets at once.

        Args:
            x: Test inputs, shape (n_points, n_features).

        Returns:
            Tuple of (means, stds) each shape (n_points, n_targets).
        """
        x = np.atleast_2d(x)
        if x.ndim == 1:
            x = x.reshape(-1, 1)

        n_points = len(x)
        n_targets = len(self._surrogates)
        means = np.zeros((n_points, n_targets))
        stds = np.zeros((n_points, n_targets))

        for i, surr in enumerate(self._surrogates):
            if surr is None:
                continue
            m, s = surr.predict(x)
            means[:, i] = m
            stds[:, i] = s

        return means, stds

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def target_names(self) -> list[str]:
        return self._target_names

    @property
    def y_train_transformed(self) -> np.ndarray:
        """Training targets for the first target (for backward compat)."""
        if not self._surrogates or self._surrogates[0] is None:
            return np.array([])
        return self._surrogates[0].y_train_transformed

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict using the first target's surrogate (for backward compat).

        Args:
            x: Test inputs, shape (n_points, n_features).

        Returns:
            Tuple of (mean, std) each shape (n_points,).
        """
        x = np.atleast_2d(x)
        if x.ndim == 1:
            x = x.reshape(-1, 1)

        if not self._surrogates or self._surrogates[0] is None:
            n = len(x)
            return np.zeros(n), np.zeros(n)

        return self._surrogates[0].predict(x)


def create_surrogate(config: SurrogateConfig) -> SurrogateProtocol:
    """Factory function to create a surrogate from config."""
    from axiom.models.surrogates import SurrogateKind

    if config.kind == SurrogateKind.GP:
        length_scale = config.length_scale
        if isinstance(length_scale, list):
            length_scale = float(length_scale[0]) if length_scale else 1.0
        elif length_scale is None:
            length_scale = 1.0
        return GPSurrogate(
            kernel=config.kernel,
            length_scale=float(length_scale),
            noise=config.noise,
            normalize=config.normalize,
        )
    elif config.kind == SurrogateKind.RF:
        return RFSurrogate(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
        )
    elif config.kind == SurrogateKind.CUSTOM:
        if config.custom_module and config.custom_class:
            import importlib

            module = importlib.import_module(config.custom_module)
            cls = getattr(module, config.custom_class)
            params = config.custom_params or {}
            model = cls(**params)
            return CustomSurrogate(model)
        raise ValueError("Custom surrogate requires custom_module and custom_class")
    else:
        return GPSurrogate(
            kernel=config.kernel,
            noise=config.noise,
            normalize=config.normalize,
        )
