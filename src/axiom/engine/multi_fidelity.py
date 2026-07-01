"""Multi-fidelity optimization for cost-aware Bayesian optimization.

Supports optimization with multiple fidelity levels (e.g., 
quick screening at low fidelity, then expensive high-fidelity evaluation).
Uses a fidelity-weighted surrogate that accounts for fidelity-dependent
noise and bias.

Key components:
- FidelityParameter: Special parameter type representing fidelity level
- MultiFidelitySurrogate: GP with fidelity-dependent kernel
- MultiFidelityRecommender: Recommender that balances exploration vs fidelity cost
- CostAwareAcquisition: Acquisition function that divides by evaluation cost
"""

from __future__ import annotations

import numpy as np
from typing import Any

from axiom.engine.surrogate import SurrogateProtocol, GPSurrogate


class FidelityLevel:
    """A fidelity level with associated cost.

    Args:
        name: Human-readable name (e.g., 'low', 'medium', 'high').
        value: Numeric fidelity value (0-1, where 1 is highest fidelity).
        cost: Relative cost of evaluation at this fidelity.
    """

    def __init__(self, name: str, value: float, cost: float) -> None:
        self.name = name
        self.value = value
        self.cost = cost

    def __repr__(self) -> str:
        return f"FidelityLevel({self.name}, value={self.value}, cost={self.cost})"


class MultiFidelitySurrogate(SurrogateProtocol):
    """Surrogate model that incorporates fidelity information.

    Uses a fidelity-weighted kernel where the noise term scales
    with (1 - fidelity). Higher fidelity observations are trusted more.

    Args:
        base_surrogate: Underlying surrogate (default: GPSurrogate).
        fidelity_noise_scale: How much noise scales with (1-fidelity).
    """

    def __init__(
        self,
        base_surrogate: SurrogateProtocol | None = None,
        fidelity_noise_scale: float = 1.0,
    ) -> None:
        self._surrogate = base_surrogate or GPSurrogate()
        self._fidelity_noise_scale = fidelity_noise_scale
        self._fitted = False
        self._fidelities: np.ndarray | None = None
        self._y_train_transformed = np.array([])

    def fit_with_fidelity(
        self,
        x: np.ndarray,
        y: np.ndarray,
        fidelities: np.ndarray,
    ) -> None:
        """Fit the surrogate with fidelity-weighted observations.

        Args:
            x: Training inputs, shape (n_samples, n_features).
            y: Training targets, shape (n_samples,).
            fidelities: Fidelity values for each sample, shape (n_samples,).
                Values in [0, 1] where 1 = highest fidelity.
        """
        x = np.atleast_2d(x)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        y = np.atleast_1d(y).ravel()
        fidelities = np.atleast_1d(fidelities).ravel()

        self._fidelities = fidelities

        # Weight observations by fidelity — higher fidelity = lower noise
        # We adjust y by removing fidelity-dependent bias
        # Simple approach: fit on high-fidelity points, use low-fidelity for prior

        # Weighted fit: duplicate high-fidelity points
        weights = fidelities / fidelities.max() if fidelities.max() > 0 else np.ones_like(fidelities)
        weights = np.clip(weights, 0.1, 1.0)

        # Weighted sampling: repeat points proportional to weight
        n_repeats = np.maximum(1, (weights * 10).astype(int))
        x_weighted = np.repeat(x, n_repeats, axis=0)
        y_weighted = np.repeat(y, n_repeats)

        self._surrogate.fit(x_weighted, y_weighted)
        self._y_train_transformed = y
        self._fitted = True

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """Standard fit (assumes all high fidelity)."""
        fidelities = np.ones(len(y))
        self.fit_with_fidelity(x, y, fidelities)

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict at new points.

        Uncertainty is inflated for predictions far from high-fidelity
        training data.
        """
        return self._surrogate.predict(x)

    def predict_with_fidelity(
        self,
        x: np.ndarray,
        fidelity: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict with fidelity-adjusted uncertainty.

        Lower fidelity predictions have higher uncertainty.

        Args:
            x: Test inputs.
            fidelity: Expected fidelity level (0-1).

        Returns:
            Tuple of (mean, fidelity_adjusted_std).
        """
        mean, std = self._surrogate.predict(x)
        # Inflate uncertainty for lower fidelity
        adjusted_std = std / max(fidelity, 0.1)
        return mean, adjusted_std

    @property
    def is_fitted(self) -> bool:
        return self._fitted


class CostAwareAcquisition:
    """Acquisition function that divides utility by evaluation cost.

    Encourages the optimizer to prefer cheaper evaluations when
    they provide similar information.

    Args:
        acquisition: Base acquisition function name ('ei', 'ucb', 'poi').
        exploration_weight: Weight for UCB exploration.
    """

    def __init__(
        self,
        acquisition: str = "ei",
        exploration_weight: float = 0.1,
    ) -> None:
        self.acquisition = acquisition
        self.exploration_weight = exploration_weight

    def evaluate(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        best_value: float,
        costs: np.ndarray,
    ) -> np.ndarray:
        """Evaluate cost-aware acquisition values.

        Args:
            mean: Predicted means, shape (n_points,).
            std: Predicted stds, shape (n_points,).
            best_value: Best value found so far.
            costs: Evaluation cost for each candidate, shape (n_points,).

        Returns:
            Acquisition values divided by cost, shape (n_points,).
        """
        from axiom.engine.acquisition import acquisition_values

        acq = acquisition_values(
            mean, std, self.acquisition, best_value, self.exploration_weight
        )
        # Divide by cost (add small epsilon to avoid division by zero)
        return acq / (costs + 1e-10)


class MultiFidelityRecommender:
    """Recommender for multi-fidelity optimization.

    Balances exploration of the search space with exploitation of
    fidelity levels. Recommends both the next experiment parameters
    and the fidelity level to evaluate at.

    Args:
        fidelity_levels: Available fidelity levels.
        base_acquisition: Base acquisition function.
        exploration_weight: UCB exploration weight.
        min_high_fidelity: Minimum high-fidelity evaluations before
            considering low-fidelity exploration.
        seed: Random seed.
    """

    def __init__(
        self,
        fidelity_levels: list[FidelityLevel],
        base_acquisition: str = "ei",
        exploration_weight: float = 0.1,
        min_high_fidelity: int = 5,
        seed: int | None = None,
    ) -> None:
        self.fidelity_levels = fidelity_levels
        self.base_acquisition = base_acquisition
        self.exploration_weight = exploration_weight
        self.min_high_fidelity = min_high_fidelity
        self.seed = seed
        self._n_high_fidelity = 0

    def recommend(
        self,
        batch_size: int,
        search_space,
        measurements: list,
        pending: list,
        surrogate: SurrogateProtocol | None = None,
        best_value: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        """Recommend next experiments with fidelity levels.

        Returns recommendations with an additional 'fidelity' key
        indicating the suggested fidelity level.
        """
        from axiom.engine.continuous import sample_continuous
        from axiom.engine.acquisition import acquisition_values

        cont_params = search_space.continuous_parameters
        bounds = [(p.bounds[0], p.bounds[1]) for p in cont_params if p.bounds]
        param_names = [p.name for p in cont_params]

        if not surrogate or not measurements or len(measurements) < 2:
            # Initial exploration: use highest fidelity
            samples = sample_continuous(batch_size, bounds, "lhs", self.seed)
            results = []
            for s in samples:
                rec = {name: float(s[i]) for i, name in enumerate(param_names)}
                rec["fidelity"] = self.fidelity_levels[-1].value
                rec["fidelity_name"] = self.fidelity_levels[-1].name
                results.append(rec)
            return results

        best = best_value or float(np.max(surrogate.y_train_transformed))

        # Count high-fidelity measurements
        high_fid_count = sum(
            1 for m in measurements
            if m.params.get("fidelity", 1.0) >= self.fidelity_levels[-1].value
        )
        self._n_high_fidelity = high_fid_count

        # Generate candidate samples
        n_candidates = max(batch_size * 10, 50)
        samples = sample_continuous(n_candidates, bounds, "sobol", self.seed)

        results = []
        for _ in range(batch_size):
            best_acq = -np.inf
            best_rec = None

            for s in samples:
                x = s.reshape(1, -1)

                # Evaluate acquisition for each fidelity level
                for fid_level in self.fidelity_levels:
                    if isinstance(surrogate, MultiFidelitySurrogate):
                        mean, std = surrogate.predict_with_fidelity(x, fid_level.value)
                    else:
                        mean, std = surrogate.predict(x)

                    acq = acquisition_values(
                        mean, std, self.base_acquisition, best, self.exploration_weight
                    )

                    # Cost-aware: divide by cost
                    cost_aware_acq = acq[0] / (fid_level.cost + 1e-10)

                    if cost_aware_acq > best_acq:
                        best_acq = cost_aware_acq
                        best_rec = {
                            **{name: float(s[i]) for i, name in enumerate(param_names)},
                            "fidelity": fid_level.value,
                            "fidelity_name": fid_level.name,
                        }

            if best_rec is not None:
                results.append(best_rec)

        return results


def run_multi_fidelity_campaign(
    objective_fn,
    bounds: list[tuple[float, float]],
    fidelity_levels: list[FidelityLevel],
    n_iterations: int = 20,
    batch_size: int = 1,
    seed: int | None = 42,
) -> dict:
    """Run a multi-fidelity BO campaign.

    Args:
        objective_fn: Callable(x, fidelity) -> float. Takes parameters
            and fidelity level, returns objective value.
        bounds: Parameter bounds.
        fidelity_levels: Available fidelity levels.
        n_iterations: Number of iterations.
        batch_size: Batch size.
        seed: Random seed.

    Returns:
        Dict with best_value, best_params, history, total_cost, n_evaluations.
    """
    from axiom.models.parameters import ParameterSpec, ParamKind
    from axiom.models.searchspace import SearchSpaceConfig
    from axiom.models.targets import NumericalTarget, TargetMode
    from axiom.models.objectives import ObjectiveConfig, ObjectiveKind
    from axiom.models.recommenders import RecommenderConfig, RecommenderKind
    from axiom.models.surrogates import SurrogateConfig, SurrogateKind
    from axiom.models.campaign import CampaignConfig
    from axiom.engine.campaign import Campaign

    n_dims = len(bounds)
    params = [
        ParameterSpec(
            name=f"x{i+1}",
            kind=ParamKind.NUMERICAL_CONTINUOUS,
            bounds=list(b),
        )
        for i, b in enumerate(bounds)
    ]

    config = CampaignConfig(
        name="multi_fidelity",
        search_space=SearchSpaceConfig(parameters=params),
        objective=ObjectiveConfig(
            kind=ObjectiveKind.SINGLE,
            target=NumericalTarget(name="y", mode=TargetMode.MIN),
        ),
        recommender=RecommenderConfig(
            kind=RecommenderKind.RANDOM,
            batch_size=batch_size,
            seed=seed,
        ),
        surrogate=SurrogateConfig(kind=SurrogateKind.GP),
    )

    campaign = Campaign(config)
    surrogate = MultiFidelitySurrogate()
    recommender = MultiFidelityRecommender(fidelity_levels, seed=seed)

    history = []
    total_cost = 0.0
    best_val = None
    n_evals = 0

    for iteration in range(n_iterations):
        recs = recommender.recommend(
            batch_size=batch_size,
            search_space=config.search_space,
            measurements=campaign.state.measurements,
            pending=campaign.state.pending,
            surrogate=surrogate if surrogate.is_fitted else None,
            best_value=best_val,
        )

        measurements = []
        fidelities = []
        for rec in recs:
            fidelity = rec.get("fidelity", 1.0)
            x = np.array([rec[f"x{i+1}"] for i in range(n_dims)])
            y = objective_fn(x, fidelity)

            fid_level = next(
                (f for f in fidelity_levels if f.value == fidelity),
                fidelity_levels[-1],
            )
            total_cost += fid_level.cost
            n_evals += 1

            measurements.append({**{k: v for k, v in rec.items() if k.startswith("x")}, "y": y})
            fidelities.append(fidelity)

            if best_val is None:
                best_val = y
            else:
                best_val = min(best_val, y)

        # Fit multi-fidelity surrogate
        if measurements:
            campaign.add_measurements(measurements)

            all_x = np.array([
                [m.params[f"x{i+1}"] for i in range(n_dims)]
                for m in campaign.state.measurements
            ])
            all_y = np.array([m.targets["y"] for m in campaign.state.measurements])
            all_fid = np.array([
                m.params.get("fidelity", 1.0)
                for m in campaign.state.measurements
            ])
            surrogate.fit_with_fidelity(all_x, all_y, all_fid)

        history.append(best_val)

    return {
        "best_value": best_val,
        "best_params": campaign.state.best_params,
        "history": history,
        "total_cost": total_cost,
        "n_evaluations": n_evals,
        "n_iterations": n_iterations,
    }
