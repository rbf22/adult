"""Campaign lifecycle and recommend/add_measurements loop."""

from __future__ import annotations

import itertools
import math
import uuid

import numpy as np

from axiom.engine.recommender import (
    RecommenderProtocol,
    create_recommender,
    create_recommender_for_space,
    _enumerate_candidates,
    _candidates_to_matrix,
)
from axiom.engine.surrogate import (
    SurrogateProtocol,
    create_surrogate,
)
from axiom.models.campaign import (
    CampaignConfig,
    CampaignState,
    Measurement,
    PendingExperiment,
)
from axiom.models.parameters import ParamKind
from axiom.models.recommenders import RecommenderKind, RecommenderConfig
from axiom.models.searchspace import SearchSpaceConfig
from axiom.models.objectives import ObjectiveConfig, ObjectiveKind
from axiom.models.targets import NumericalTarget, TargetMode
from axiom.models.parameters import ParameterSpec
from axiom.rust.bindings import RUST_AVAILABLE, RustSearchSpace, RustGPRegressor, rust_score_candidates


class Campaign:
    """A Bayesian optimization campaign.

    Manages the search space, objective, recommender, and surrogate model.
    Accumulates measurements and produces recommendations.
    """

    def __init__(self, config: CampaignConfig, state: CampaignState | None = None):
        self.config = config
        self.state = state or CampaignState(config=config)

        # Build search space
        self._search_space = self._build_search_space()

        # Build recommender and surrogate (space-aware)
        self._recommender = create_recommender_for_space(config.recommender, config.search_space)
        self._surrogate = create_surrogate(config.surrogate)
        self._fitted = False

        # Transfer learning sources
        self._transfer_sources: list[Campaign] = []
        self._transfer_weight: float = 0.5

        # Multi-target surrogate for Pareto objectives
        self._multi_target_surrogate = None

        # Convergence detector
        self._convergence_detector = None

        # Experiment trackers
        self._trackers: list = []

    def _build_search_space(self) -> RustSearchSpace:
        """Build the search space from config."""
        params = []
        for p in self.config.search_space.parameters:
            param_dict: dict = {
                "name": p.name,
                "kind": p.kind.value,
            }
            if p.values is not None:
                param_dict["values"] = p.values
            if p.bounds is not None:
                param_dict["bounds"] = p.bounds
            if p.encoder is not None:
                param_dict["encoder"] = p.encoder
            params.append(param_dict)

        constraints = []
        for c in self.config.search_space.constraints:
            constraints.append({
                "kind": c.kind.value,
                "parameters": c.parameters,
            })

        return RustSearchSpace(params, constraints if constraints else None)

    @property
    def id(self) -> str:
        return self.state.id

    @property
    def iteration(self) -> int:
        return self.state.iteration

    @property
    def best_value(self) -> float | None:
        return self.state.best_value

    @property
    def best_params(self) -> dict[str, float | int | str] | None:
        return self.state.best_params

    @property
    def n_measurements(self) -> int:
        return len(self.state.measurements)

    @property
    def recommender(self) -> RecommenderProtocol:
        return self._recommender

    def add_transfer_source(self, campaign: Campaign, weight: float = 0.5) -> None:
        """Add a source campaign for transfer learning.

        Data from the source campaign will be used to augment training
        data when fitting the surrogate, weighted by similarity.

        Args:
            campaign: Source campaign to transfer from.
            weight: Weight for source data (0-1, lower = less influence).
        """
        self._transfer_sources.append(campaign)
        self._transfer_weight = weight
        self._fitted = False  # force refit

    def validate_measurement(self, measurement: dict[str, float | int | str]) -> bool:
        """Check if a measurement is within the search space.

        Args:
            measurement: Dict with parameter values and target values.

        Returns:
            True if all parameters are within the search space.
        """
        target_names = {t.name for t in self.config.objective.get_targets()}
        param_names = {p.name for p in self.config.search_space.parameters}

        for key, val in measurement.items():
            if key in target_names:
                continue
            if key not in param_names:
                return False

            param_spec = next(
                (p for p in self.config.search_space.parameters if p.name == key),
                None,
            )
            if param_spec is None:
                return False

            from axiom.models.parameters import ParamKind

            if param_spec.kind in (ParamKind.CATEGORICAL, ParamKind.NUMERICAL_DISCRETE, ParamKind.ENCODED):
                if param_spec.values and val not in param_spec.values:
                    return False
            elif param_spec.kind == ParamKind.NUMERICAL_CONTINUOUS:
                if param_spec.bounds:
                    if not (param_spec.bounds[0] <= float(val) <= param_spec.bounds[1]):
                        return False

        return True

    def get_surrogate(self) -> SurrogateProtocol | None:
        """Get the current surrogate model (fitted or not).

        Returns:
            The surrogate model, or None if not yet created.
        """
        if self._fitted:
            return self._surrogate
        return None

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Get posterior predictions at arbitrary points.

        Args:
            x: Input points, shape (n_points, n_features).

        Returns:
            Tuple of (mean, std) each shape (n_points,).
        """
        if not self._fitted:
            raise RuntimeError("Surrogate not fitted. Add measurements first.")
        return self._surrogate.predict(x)

    def acquisition_values(self, x: np.ndarray | None = None) -> np.ndarray:
        """Get acquisition function values at candidate points.

        Args:
            x: Input points. If None, uses all search space candidates.

        Returns:
            Acquisition function values, shape (n_points,).
        """
        from axiom.engine.acquisition import acquisition_values as _acq_values

        if not self._fitted:
            raise RuntimeError("Surrogate not fitted. Add measurements first.")

        if x is None:
            candidates = _enumerate_candidates(self.config.search_space)
            x = _candidates_to_matrix(candidates, self.config.search_space)

        mean, std = self._surrogate.predict(x)
        best = self.state.best_value or float(np.max(self._surrogate.y_train_transformed))
        return _acq_values(
            mean, std,
            self.config.recommender.acquisition,
            best,
            self.config.recommender.exploration_weight,
        )

    def non_dominated_measurements(self) -> list[Measurement]:
        """Get the Pareto-optimal (non-dominated) measurements.

        For single-objective, returns the best measurement.
        For multi-objective, returns the Pareto front.
        """
        from axiom.engine.pareto import non_dominated_set

        targets = self.config.objective.get_targets()
        if len(targets) == 1:
            target_name = targets[0].name
            best = None
            best_val = float("-inf")
            for m in self.state.measurements:
                val = m.targets.get(target_name)
                if val is not None:
                    transformed = targets[0].transform(val)
                    if transformed > best_val:
                        best_val = transformed
                        best = m
            return [best] if best is not None else []

        # Multi-objective: build objective matrix
        points = []
        measurements = []
        for m in self.state.measurements:
            row = []
            valid = True
            for t in targets:
                val = m.targets.get(t.name)
                if val is None:
                    valid = False
                    break
                row.append(t.transform(val))
            if valid:
                points.append(row)
                measurements.append(m)

        if not points:
            return []

        points_arr = np.array(points)
        mask = non_dominated_set(points_arr)
        return [measurements[i] for i in range(len(measurements)) if mask[i]]

    def recommend(self, batch_size: int | None = None) -> list[dict[str, float | int | str]]:
        """Get next experiment recommendations.

        Args:
            batch_size: Number of recommendations to return. Defaults to config recommender batch_size.

        Returns:
            List of parameter dicts representing recommended experiments.
        """
        import logging
        import time

        logger = logging.getLogger("axiom.campaign")
        batch_size = batch_size or self.config.recommender.batch_size

        t0 = time.perf_counter()

        # Check acquisition/objective compatibility (warns on first call)
        if not self._fitted and self.state.measurements:
            self._check_acquisition_objective_compatibility()

        # Fit surrogate if we have measurements
        if self.state.measurements and not self._fitted:
            self._fit_surrogate()
            logger.debug(
                "Fitted surrogate for campaign %s with %d measurements",
                self.state.id, len(self.state.measurements),
            )

        surrogate = self._surrogate if self._fitted else None

        # For Pareto objectives, use multi-target surrogate
        from axiom.models.objectives import ObjectiveKind
        if self.config.objective.kind == ObjectiveKind.PARETO and self._fitted:
            surrogate = self._multi_target_surrogate

        recs = self._recommender.recommend(
            batch_size=batch_size,
            search_space=self.config.search_space,
            measurements=self.state.measurements,
            pending=self.state.pending,
            surrogate=surrogate,
            best_value=self.state.best_value,
        )

        # Auto-mark recommended experiments as pending
        if self.config.recommender.allow_pending and recs:
            self.mark_pending(recs)

        elapsed = time.perf_counter() - t0
        logger.info(
            "Campaign %s: recommended %d experiments in %.3fs",
            self.state.id, len(recs), elapsed,
        )

        return recs

    def check_convergence(self) -> bool:
        """Check if the optimization has converged.

        Uses a ConvergenceDetector to monitor best-value plateau.
        Creates one lazily if not configured.

        Returns:
            True if converged, False otherwise.
        """
        if self._convergence_detector is None:
            from axiom.engine.convergence import ConvergenceDetector
            self._convergence_detector = ConvergenceDetector()

        return self._convergence_detector.update(self.state.best_value)

    def configure_convergence(
        self,
        method: str = "plateau",
        patience: int = 5,
        tol: float = 1e-4,
        min_iterations: int = 10,
    ) -> None:
        """Configure convergence detection parameters.

        Args:
            method: Detection method: 'plateau', 'improvement_ratio', or 'uncertainty'.
            patience: Iterations without improvement before declaring convergence.
            tol: Minimum improvement threshold.
            min_iterations: Minimum iterations before convergence can be declared.
        """
        from axiom.engine.convergence import ConvergenceDetector
        self._convergence_detector = ConvergenceDetector(
            method=method,
            patience=patience,
            tol=tol,
            min_iterations=min_iterations,
        )

    @property
    def is_converged(self) -> bool:
        """Whether convergence has been detected."""
        if self._convergence_detector is None:
            return False
        return self._convergence_detector.is_converged

    def add_tracker(self, tracker) -> None:
        """Add an experiment tracker to receive campaign events."""
        self._trackers.append(tracker)
        tracker.log_campaign_start(self.state.id, self.config.model_dump(mode="json"))

    def remove_tracker(self, tracker) -> None:
        """Remove a tracker."""
        if tracker in self._trackers:
            self._trackers.remove(tracker)

    def _notify_trackers(self, event: str, **kwargs) -> None:
        """Notify all trackers of an event."""
        for tracker in self._trackers:
            try:
                method = getattr(tracker, event, None)
                if method:
                    method(self.state.id, **kwargs)
            except Exception as e:
                import logging
                logging.getLogger("axiom.tracking").warning(
                    "Tracker %s failed on %s: %s", type(tracker).__name__, event, e
                )

    def close_trackers(self) -> None:
        """Close all trackers."""
        for tracker in self._trackers:
            try:
                tracker.close()
            except Exception:
                pass
        self._trackers.clear()

    def _get_candidates(self) -> list[dict[str, str]]:
        """Get valid candidates from the search space."""
        return self._search_space.enumerate()

    def _get_measured_keys(self) -> set[str]:
        """Get set of already-measured candidate keys."""
        measured = set()
        for m in self.state.measurements:
            key = self._candidate_key(m.params)
            measured.add(key)
        return measured

    def _get_pending_keys(self) -> set[str]:
        """Get set of pending candidate keys."""
        pending = set()
        for p in self.state.pending:
            key = self._candidate_key(p.params)
            pending.add(key)
        return pending

    def _candidate_key(self, params: dict[str, float | int | str]) -> str:
        """Create a hashable key from a parameter dict."""
        return "|".join(f"{k}={v}" for k, v in sorted(params.items()))

    def _prepare_training_data(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Prepare training data from measurements.

        Handles single-target, desirability, and binary objectives.
        For Pareto objectives, trains on the first target (use separate
        surrogates for multi-objective in future).
        """
        if not self.state.measurements:
            return None, None

        from axiom.models.objectives import ObjectiveKind

        obj = self.config.objective
        targets = obj.get_targets()
        param_names = self.config.search_space.parameter_names

        x_list = []
        y_list = []

        for m in self.state.measurements:
            row = []
            for pname in param_names:
                val = m.params.get(pname)
                if val is None:
                    row.append(0.0)
                elif isinstance(val, (int, float)):
                    row.append(float(val))
                else:
                    param_spec = next(
                        (p for p in self.config.search_space.parameters if p.name == pname),
                        None,
                    )
                    if param_spec and param_spec.values:
                        try:
                            row.append(float(param_spec.values.index(val)))
                        except ValueError:
                            row.append(0.0)
                    else:
                        row.append(0.0)
            x_list.append(row)

            # Compute y based on objective kind
            if obj.kind == ObjectiveKind.DESIRABILITY:
                # Need all target values for scalarization
                raw_values = {k: float(v) for k, v in m.targets.items()}
                if not raw_values:
                    continue
                try:
                    y_val = obj.scalarize(raw_values)
                    y_list.append(y_val)
                except (KeyError, ValueError):
                    continue
            elif obj.kind == ObjectiveKind.SINGLE:
                target_name = targets[0].name
                raw_target = m.targets.get(target_name)
                if raw_target is None:
                    continue
                y_list.append(targets[0].transform(float(raw_target)))
            else:
                # Pareto: train on first target (simple approach)
                target_name = targets[0].name
                raw_target = m.targets.get(target_name)
                if raw_target is None:
                    continue
                y_list.append(targets[0].transform(float(raw_target)))

        if not x_list or not y_list:
            return None, None

        return np.array(x_list), np.array(y_list)

    def _fit_surrogate(self) -> None:
        """Fit the GP surrogate model, optionally using transfer learning data."""
        from axiom.models.objectives import ObjectiveKind
        from axiom.engine.surrogate import MultiTargetSurrogate

        x_train, y_train = self._prepare_training_data()
        if x_train is None or len(x_train) < 2:
            return

        # Augment with transfer learning data if available
        if self._transfer_sources:
            from axiom.engine.transfer import (
                TransferLearningConfig,
                collect_transfer_data,
                augment_training_data,
            )

            tl_config = TransferLearningConfig(
                source_campaigns=self._transfer_sources,
                weight=self._transfer_weight,
            )
            x_source, y_source, w_source = collect_transfer_data(
                self._transfer_sources,
                self.config,
                tl_config,
            )
            if x_source is not None and len(x_source) > 0:
                x_train, y_train, _ = augment_training_data(
                    x_train, y_train, x_source, y_source, w_source
                )

        self._surrogate.fit(x_train, y_train)
        self._fitted = True

        # Fit multi-target surrogate for Pareto objectives
        if self.config.objective.kind == ObjectiveKind.PARETO:
            self._fit_multi_target_surrogate(x_train)

    def _fit_multi_target_surrogate(self, x_train: np.ndarray) -> None:
        """Fit per-target surrogates for multi-objective optimization."""
        from axiom.engine.surrogate import MultiTargetSurrogate

        targets = self.config.objective.get_targets()
        param_names = self.config.search_space.parameter_names

        # Build per-target y arrays
        y_dict = {}
        for t in targets:
            y_vals = []
            for m in self.state.measurements:
                raw = m.targets.get(t.name)
                if raw is not None:
                    y_vals.append(t.transform(float(raw)))
                else:
                    y_vals.append(float("nan"))
            y_dict[t.name] = np.array(y_vals)

        if not y_dict or len(x_train) < 2:
            return

        self._multi_target_surrogate = MultiTargetSurrogate()
        self._multi_target_surrogate.fit_multi(x_train, y_dict)

    def add_measurements(self, measurements: list[dict[str, float | int | str]]) -> None:
        """Add experimental measurements to the campaign.

        If a measurement with the same parameters already exists, the
        target values are averaged with the new measurement.

        Args:
            measurements: List of dicts with parameter values and target values.
                Each dict must contain all parameter names and at least one target.
        """
        from axiom.models.objectives import ObjectiveKind

        targets = self.config.objective.get_targets()
        target_names = [t.name for t in targets]
        obj = self.config.objective

        for m in measurements:
            params = {k: v for k, v in m.items() if k not in target_names}
            targets_dict = {k: v for k, v in m.items() if k in target_names}

            # Check for duplicate measurement (same params)
            key = self._candidate_key(params)
            existing_idx = None
            for idx, existing in enumerate(self.state.measurements):
                if self._candidate_key(existing.params) == key:
                    existing_idx = idx
                    break

            if existing_idx is not None:
                # Average target values with existing measurement
                existing = self.state.measurements[existing_idx]
                for tname, tval in targets_dict.items():
                    if tname in existing.targets:
                        existing.targets[tname] = (float(existing.targets[tname]) + float(tval)) / 2.0
                    else:
                        existing.targets[tname] = float(tval)
                measurement = existing
            else:
                measurement = Measurement(params=params, targets=targets_dict)
                self.state.measurements.append(measurement)

            # Update best value
            if obj.kind == ObjectiveKind.DESIRABILITY:
                try:
                    raw_values = {k: float(v) for k, v in targets_dict.items()}
                    scalar = obj.scalarize(raw_values)
                    if self.state.best_value is None or scalar > self.state.best_value:
                        self.state.best_value = scalar
                        self.state.best_params = dict(params)
                except (KeyError, ValueError):
                    pass
            elif len(targets) == 1:
                raw_val = targets_dict.get(targets[0].name)
                if raw_val is not None:
                    transformed = targets[0].transform(float(raw_val))
                    if self.state.best_value is None or transformed > self.state.best_value:
                        self.state.best_value = transformed
                        self.state.best_params = dict(params)

        self.state.iteration += 1
        self.state.touch()

        # Refit surrogate on next recommend call
        self._fitted = False

    def mark_pending(self, experiments: list[dict[str, float | int | str]]) -> None:
        """Mark experiments as pending (in-progress)."""
        from datetime import datetime, timedelta, timezone

        timeout = self.config.recommender.pending_timeout_seconds
        now = datetime.now(timezone.utc)

        for exp in experiments:
            expires_at = None
            if timeout is not None:
                expires_at = (now + timedelta(seconds=timeout)).isoformat()
            pending = PendingExperiment(params=exp, expires_at=expires_at)
            self.state.pending.append(pending)
        self.state.touch()

    def clear_pending(self, params: dict[str, float | int | str] | None = None) -> None:
        """Clear pending experiments.

        Args:
            params: If given, only clear matching pending experiments.
                   If None, clear all.
        """
        if params is None:
            self.state.pending.clear()
        else:
            key = self._candidate_key(params)
            self.state.pending = [
                p for p in self.state.pending if self._candidate_key(p.params) != key
            ]
        self.state.touch()

    def expire_pending(self) -> int:
        """Auto-expire pending experiments that have passed their timeout.

        Returns:
            Number of expired pending experiments removed.
        """
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        expired = []
        remaining = []
        for p in self.state.pending:
            if p.expires_at is not None:
                try:
                    expiry = datetime.fromisoformat(p.expires_at)
                    if expiry <= now:
                        expired.append(p)
                        continue
                except ValueError:
                    pass
            remaining.append(p)

        self.state.pending = remaining
        if expired:
            self.state.touch()
        return len(expired)

    def clear_measurements(self) -> None:
        """Remove all measurements and reset optimization state."""
        self.state.measurements.clear()
        self.state.pending.clear()
        self.state.iteration = 0
        self.state.best_value = None
        self.state.best_params = None
        self._fitted = False
        self._multi_target_surrogate = None
        self.state.touch()

    def to_dataframe(self):
        """Export measurements to a polars DataFrame.

        Returns:
            A polars DataFrame with one row per measurement, containing
            all parameter columns, target columns, timestamp, and metadata.
        """
        import polars as pl

        if not self.state.measurements:
            param_names = self.config.search_space.parameter_names
            target_names = [t.name for t in self.config.objective.get_targets()]
            cols = param_names + target_names + ["timestamp"]
            return pl.DataFrame({c: [] for c in cols})

        rows = []
        for m in self.state.measurements:
            row = dict(m.params)
            row.update(m.targets)
            row["timestamp"] = m.timestamp
            if m.metadata:
                for k, v in m.metadata.items():
                    row[f"_meta_{k}"] = v
            rows.append(row)

        return pl.DataFrame(rows)

    def from_dataframe(self, df) -> None:
        """Import measurements from a polars or pandas DataFrame.

        Args:
            df: DataFrame with parameter and target columns.
                Columns starting with '_meta_' are treated as metadata.
        """
        import polars as pl

        if isinstance(df, pl.DataFrame):
            data = df.to_dicts()
        else:
            data = df.to_dict(orient="records")

        target_names = {t.name for t in self.config.objective.get_targets()}
        param_names = {p.name for p in self.config.search_space.parameters}

        measurements = []
        for row in data:
            params = {k: v for k, v in row.items() if k in param_names}
            targets = {k: float(v) for k, v in row.items() if k in target_names and v is not None}
            metadata = {
                k[6:]: str(v) for k, v in row.items() if k.startswith("_meta_") and v is not None
            }
            if params and targets:
                measurements.append({**params, **targets, **(metadata if metadata else {})})

        if measurements:
            self.add_measurements(measurements)

    @classmethod
    def maximize(
        cls,
        name: str,
        parameters: list[ParameterSpec],
        target_name: str = "objective",
        recommender_kind: RecommenderKind = RecommenderKind.BAYESIAN,
        seed: int | None = None,
    ) -> Campaign:
        """Create a campaign to maximize a single target.

        Args:
            name: Campaign name.
            parameters: List of parameter specifications.
            target_name: Name of the target to maximize.
            recommender_kind: Recommender strategy to use.
            seed: Random seed for reproducibility.

        Returns:
            A new Campaign configured for maximization.
        """
        config = CampaignConfig(
            name=name,
            search_space=SearchSpaceConfig(parameters=parameters),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name=target_name, mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(kind=recommender_kind, seed=seed),
        )
        return cls(config)

    @classmethod
    def minimize(
        cls,
        name: str,
        parameters: list[ParameterSpec],
        target_name: str = "objective",
        recommender_kind: RecommenderKind = RecommenderKind.BAYESIAN,
        seed: int | None = None,
    ) -> Campaign:
        """Create a campaign to minimize a single target.

        Args:
            name: Campaign name.
            parameters: List of parameter specifications.
            target_name: Name of the target to minimize.
            recommender_kind: Recommender strategy to use.
            seed: Random seed for reproducibility.

        Returns:
            A new Campaign configured for minimization.
        """
        config = CampaignConfig(
            name=name,
            search_space=SearchSpaceConfig(parameters=parameters),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name=target_name, mode=TargetMode.MIN),
            ),
            recommender=RecommenderConfig(kind=recommender_kind, seed=seed),
        )
        return cls(config)

    def _check_acquisition_objective_compatibility(self) -> list[str]:
        """Check for acquisition/objective compatibility issues.

        Returns:
            List of warning messages.
        """
        import logging

        warnings = []
        obj_kind = self.config.objective.kind
        acq = self.config.recommender.acquisition

        if obj_kind == ObjectiveKind.PARETO and acq not in ("ehvi", "ts"):
            warnings.append(
                f"Pareto objective with '{acq}' acquisition: consider using 'ehvi' "
                f"or 'ts' for multi-objective optimization"
            )
        if obj_kind == ObjectiveKind.SINGLE and acq == "ehvi":
            warnings.append(
                "EHVI acquisition with single objective: use 'ei' or 'ucb' instead"
            )
        if obj_kind == ObjectiveKind.DESIRABILITY and acq == "ehvi":
            warnings.append(
                "EHVI acquisition with desirability objective: desirability is already "
                "scalarized, use 'ei' or 'ucb'"
            )

        if warnings:
            logger = logging.getLogger("axiom.campaign")
            for w in warnings:
                logger.warning(w)

        return warnings

    def get_state(self) -> CampaignState:
        """Get the current campaign state."""
        return self.state

    def summary(self) -> dict:
        """Get a summary dict of the campaign."""
        return {
            "id": self.state.id,
            "name": self.config.name,
            "iteration": self.state.iteration,
            "n_measurements": len(self.state.measurements),
            "best_value": self.state.best_value,
            "best_params": self.state.best_params,
        }

    def to_dict(self) -> dict:
        """Serialize the campaign to a plain dict.

        Returns:
            Dict with 'config' and 'state' keys, both JSON-serializable.
        """
        return {
            "config": self.config.model_dump(mode="json"),
            "state": self.state.model_dump(mode="json"),
        }

    @classmethod
    def from_dict(cls, data: dict) -> Campaign:
        """Deserialize a campaign from a plain dict.

        Args:
            data: Dict with 'config' and 'state' keys.

        Returns:
            A new Campaign instance.
        """
        config = CampaignConfig.model_validate(data["config"])
        state = CampaignState.model_validate(data["state"])
        return cls(config=config, state=state)

    def save(self, path: str) -> None:
        """Save campaign state to a JSON file.

        Args:
            path: File path to write. If path ends with '.json', writes JSON.
                  If path ends with '.msgpack', writes MessagePack (if available).
        """
        import json

        data = self.to_dict()

        if path.endswith(".msgpack"):
            try:
                import msgpack

                with open(path, "wb") as f:
                    msgpack.packb(data, f)
            except ImportError:
                # Fall back to JSON
                json_path = path.rsplit(".", 1)[0] + ".json"
                with open(json_path, "w") as f:
                    json.dump(data, f, indent=2)
        else:
            with open(path, "w") as f:
                json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> Campaign:
        """Load a campaign from a JSON or MessagePack file.

        Args:
            path: File path to read.

        Returns:
            A new Campaign instance.
        """
        import json

        if path.endswith(".msgpack"):
            import msgpack

            with open(path, "rb") as f:
                data = msgpack.unpackb(f.read(), raw=False)
        else:
            with open(path, "r") as f:
                data = json.load(f)

        return cls.from_dict(data)

    def restrict_subspace(
        self,
        parameter_names: list[str] | None = None,
        fixed_values: dict[str, float | int | str] | None = None,
    ) -> SearchSpaceConfig:
        """Create a restricted search space for subspace optimization.

        Args:
            parameter_names: If given, only include these parameters in the
                restricted space. Others are fixed.
            fixed_values: If given, fix specific parameters to given values.
                These parameters are removed from the search space.

        Returns:
            A new SearchSpaceConfig with the restricted parameter set.
        """
        import copy

        params = self.config.search_space.parameters
        constraints = self.config.search_space.constraints

        if parameter_names is not None:
            params = [p for p in params if p.name in parameter_names]

        if fixed_values:
            fixed_names = set(fixed_values.keys())
            params = [p for p in params if p.name not in fixed_names]
            # Filter constraints that reference fixed parameters
            constraints = [
                c for c in constraints
                if not any(pn in fixed_names for pn in c.parameters)
            ]

        return SearchSpaceConfig(
            parameters=copy.deepcopy(params),
            constraints=copy.deepcopy(constraints),
        )
