"""Recommender protocol and implementations.

Recommenders are responsible for selecting the next experiment(s) to run.
They range from simple sampling strategies (random, FPS) to Bayesian
optimization with surrogate models and acquisition functions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from axiom.engine.surrogate import SurrogateProtocol
    from axiom.models.campaign import CampaignState, Measurement
    from axiom.models.recommenders import RecommenderConfig
    from axiom.models.searchspace import SearchSpaceConfig


class RecommenderProtocol(ABC):
    """Protocol for all recommenders.

    A recommender takes the campaign state (measurements, pending experiments)
    and the search space configuration, and returns a batch of recommended
    parameter configurations.
    """

    @abstractmethod
    def recommend(
        self,
        batch_size: int,
        search_space: SearchSpaceConfig,
        measurements: list[Measurement],
        pending: list,
        surrogate: SurrogateProtocol | None = None,
        best_value: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        """Recommend the next batch of experiments.

        Args:
            batch_size: Number of experiments to recommend.
            search_space: The search space configuration.
            measurements: Already-measured experiments.
            pending: Pending (in-progress) experiments.
            surrogate: Fitted surrogate model (if applicable).
            best_value: Best objective value found so far.

        Returns:
            List of parameter dicts representing recommended experiments.
        """
        ...

    @staticmethod
    def _candidate_key(params: dict[str, float | int | str]) -> str:
        return "|".join(f"{k}={v}" for k, v in sorted(params.items()))

    @staticmethod
    def _filter_candidates(
        candidates: list[dict[str, float | int | str]],
        measurements: list[Measurement],
        pending: list,
        allow_repeated: bool = False,
        allow_pending: bool = True,
        constraints=None,
    ) -> list[dict[str, float | int | str]]:
        measured_keys = {
            RecommenderProtocol._candidate_key(m.params) for m in measurements
        }
        pending_keys = {
            RecommenderProtocol._candidate_key(p.params) for p in pending
        }
        filtered = []
        for c in candidates:
            key = RecommenderProtocol._candidate_key(c)
            if not allow_repeated and key in measured_keys:
                continue
            if not allow_pending and key in pending_keys:
                continue
            # Check constraints
            if constraints:
                if not all(con.evaluate(c) for con in constraints):
                    continue
            filtered.append(c)
        return filtered if filtered else candidates


class RandomRecommender(RecommenderProtocol):
    """Random sampling recommender."""

    def __init__(self, seed: int | None = None):
        self.seed = seed

    def recommend(
        self,
        batch_size: int,
        search_space: SearchSpaceConfig,
        measurements: list[Measurement],
        pending: list,
        surrogate: SurrogateProtocol | None = None,
        best_value: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        # Handle continuous-only spaces
        cont_params = search_space.continuous_parameters
        disc_params = search_space.discrete_parameters + search_space.encoded_parameters + search_space.task_parameters

        if cont_params and not disc_params:
            from axiom.engine.continuous import sample_continuous

            bounds = [(p.bounds[0], p.bounds[1]) for p in cont_params if p.bounds]
            param_names = [p.name for p in cont_params]

            samples = sample_continuous(
                batch_size, bounds, "lhs", self.seed,
                constraints=search_space.constraints,
                param_names=param_names,
            )
            return [
                {name: float(s[i]) for i, name in enumerate(param_names)}
                for s in samples
            ]

        candidates = _enumerate_candidates(search_space)
        candidates = self._filter_candidates(
            candidates, measurements, pending,
            allow_repeated=False, allow_pending=True,
            constraints=search_space.constraints,
        )
        rng = np.random.default_rng(self.seed)
        indices = rng.choice(
            len(candidates), size=min(batch_size, len(candidates)), replace=False
        )
        return [candidates[int(i)] for i in indices]


class FPSRecommender(RecommenderProtocol):
    """Farthest-point sampling recommender for discrete spaces."""

    def __init__(self, seed: int | None = None):
        self.seed = seed

    def recommend(
        self,
        batch_size: int,
        search_space: SearchSpaceConfig,
        measurements: list[Measurement],
        pending: list,
        surrogate: SurrogateProtocol | None = None,
        best_value: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        candidates = _enumerate_candidates(search_space)
        candidates = self._filter_candidates(
            candidates, measurements, pending, allow_repeated=False, allow_pending=True
        )
        if len(candidates) <= batch_size:
            return candidates

        matrix = _candidates_to_matrix(candidates, search_space)
        rng = np.random.default_rng(self.seed)
        selected = [int(rng.integers(len(candidates)))]

        for _ in range(batch_size - 1):
            dists = np.array([
                np.sum((matrix - matrix[s]) ** 2, axis=1) for s in selected
            ])
            min_dists = np.min(dists, axis=0)
            next_idx = int(np.argmax(min_dists))
            selected.append(next_idx)

        return [candidates[i] for i in selected]


class BayesianRecommender(RecommenderProtocol):
    """Bayesian recommender using a surrogate model and acquisition function."""

    def __init__(
        self,
        acquisition: str = "ei",
        exploration_weight: float = 0.1,
        allow_repeated: bool = False,
        allow_pending: bool = True,
    ):
        self.acquisition = acquisition
        self.exploration_weight = exploration_weight
        self.allow_repeated = allow_repeated
        self.allow_pending = allow_pending

    def recommend(
        self,
        batch_size: int,
        search_space: SearchSpaceConfig,
        measurements: list[Measurement],
        pending: list,
        surrogate: SurrogateProtocol | None = None,
        best_value: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        from axiom.rust.bindings import rust_score_candidates

        candidates = _enumerate_candidates(search_space)
        candidates = self._filter_candidates(
            candidates,
            measurements,
            pending,
            allow_repeated=self.allow_repeated,
            allow_pending=self.allow_pending,
            constraints=search_space.constraints,
        )
        if not candidates:
            return []

        if surrogate is None or not measurements:
            return RandomRecommender().recommend(
                batch_size, search_space, measurements, pending
            )

        candidate_matrix = _candidates_to_matrix(candidates, search_space)
        mean, std = surrogate.predict(candidate_matrix)

        if best_value is None:
            best_value = float(np.max(surrogate.y_train_transformed))

        # Sequential proposal for batch diversity:
        # Select top candidate, then penalize nearby candidates, repeat
        if batch_size > 1:
            from axiom.engine.acquisition import acquisition_values

            acq = acquisition_values(
                mean, std, self.acquisition, best_value, self.exploration_weight
            )
            selected_indices = []
            available = set(range(len(candidates)))

            for _ in range(min(batch_size, len(candidates))):
                if not available:
                    break
                # Find best among available
                best_idx = max(available, key=lambda i: acq[i])
                selected_indices.append(best_idx)
                available.discard(best_idx)

                # Penalize nearby candidates (distance in feature space)
                if available:
                    selected_point = candidate_matrix[best_idx]
                    for idx in list(available):
                        dist = np.sum((candidate_matrix[idx] - selected_point) ** 2)
                        penalty = np.exp(-dist / (2 * np.std(candidate_matrix, axis=0) ** 2 + 1e-10).mean())
                        acq[idx] *= penalty

            return [candidates[i] for i in selected_indices]
        else:
            indices, scores = rust_score_candidates(
                mean, std, self.acquisition, best_value, self.exploration_weight
            )
            selected = indices[:batch_size]
            return [candidates[int(i)] for i in selected]


class KMeansClusteringRecommender(RecommenderProtocol):
    """K-means clustering recommender for diverse batch selection."""

    def __init__(self, seed: int | None = None):
        self.seed = seed

    def recommend(
        self,
        batch_size: int,
        search_space: SearchSpaceConfig,
        measurements: list[Measurement],
        pending: list,
        surrogate: SurrogateProtocol | None = None,
        best_value: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        from sklearn.cluster import KMeans

        candidates = _enumerate_candidates(search_space)
        candidates = self._filter_candidates(
            candidates, measurements, pending, allow_repeated=False, allow_pending=True
        )
        if len(candidates) <= batch_size:
            return candidates

        matrix = _candidates_to_matrix(candidates, search_space)
        kmeans = KMeans(n_clusters=batch_size, random_state=self.seed, n_init=10)
        labels = kmeans.fit_predict(matrix)

        selected = []
        for cluster_id in range(batch_size):
            cluster_indices = np.where(labels == cluster_id)[0]
            if len(cluster_indices) == 0:
                continue
            center = kmeans.cluster_centers_[cluster_id]
            distances = np.sum((matrix[cluster_indices] - center) ** 2, axis=1)
            best = cluster_indices[int(np.argmin(distances))]
            selected.append(int(best))

        return [candidates[i] for i in selected]


class PAMClusteringRecommender(RecommenderProtocol):
    """Partitioning Around Medoids (PAM) clustering recommender.

    Selects actual candidate points as cluster centers (medoids),
    ensuring recommended experiments are always valid candidates.
    """

    def __init__(self, seed: int | None = None):
        self.seed = seed

    def recommend(
        self,
        batch_size: int,
        search_space: SearchSpaceConfig,
        measurements: list[Measurement],
        pending: list,
        surrogate: SurrogateProtocol | None = None,
        best_value: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        from sklearn_extra.cluster import KMedoids

        candidates = _enumerate_candidates(search_space)
        candidates = self._filter_candidates(
            candidates, measurements, pending, allow_repeated=False, allow_pending=True
        )
        if len(candidates) <= batch_size:
            return candidates

        matrix = _candidates_to_matrix(candidates, search_space)
        kmedoids = KMedoids(
            n_clusters=batch_size, random_state=self.seed, method="pam"
        )
        labels = kmedoids.fit_predict(matrix)

        # Medoid indices are the selected candidates
        medoid_indices = kmedoids.medoid_indices_
        return [candidates[int(i)] for i in medoid_indices]


class GMMClusteringRecommender(RecommenderProtocol):
    """Gaussian Mixture Model clustering recommender.

    Fits a GMM to the candidate space and selects the point closest
    to each component center.
    """

    def __init__(self, seed: int | None = None):
        self.seed = seed

    def recommend(
        self,
        batch_size: int,
        search_space: SearchSpaceConfig,
        measurements: list[Measurement],
        pending: list,
        surrogate: SurrogateProtocol | None = None,
        best_value: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        from sklearn.mixture import GaussianMixture

        candidates = _enumerate_candidates(search_space)
        candidates = self._filter_candidates(
            candidates, measurements, pending, allow_repeated=False, allow_pending=True
        )
        if len(candidates) <= batch_size:
            return candidates

        matrix = _candidates_to_matrix(candidates, search_space)
        gmm = GaussianMixture(
            n_components=batch_size, random_state=self.seed, covariance_type="diag"
        )
        labels = gmm.fit_predict(matrix)

        selected = []
        for cluster_id in range(batch_size):
            cluster_indices = np.where(labels == cluster_id)[0]
            if len(cluster_indices) == 0:
                continue
            center = gmm.means_[cluster_id]
            distances = np.sum((matrix[cluster_indices] - center) ** 2, axis=1)
            best = cluster_indices[int(np.argmin(distances))]
            selected.append(int(best))

        return [candidates[i] for i in selected]


class ActiveLearningRecommender(RecommenderProtocol):
    """Recommender for pure exploration using active learning strategies.

    Selects candidates that maximize information gain about the
    underlying function, without optimizing a specific objective.
    """

    def __init__(
        self,
        strategy: str = "uncertainty",
        seed: int | None = None,
    ):
        self.strategy = strategy
        self.seed = seed

    def recommend(
        self,
        batch_size: int,
        search_space: SearchSpaceConfig,
        measurements: list[Measurement],
        pending: list,
        surrogate: SurrogateProtocol | None = None,
        best_value: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        from axiom.engine.active_learning import (
            uncertainty_sampling,
            expected_information_gain,
            stratified_uncertainty,
        )

        candidates = _enumerate_candidates(search_space)
        candidates = self._filter_candidates(
            candidates, measurements, pending, allow_repeated=False, allow_pending=True
        )
        if len(candidates) <= batch_size:
            return candidates

        if surrogate is None or not surrogate.is_fitted:
            # No surrogate: fall back to FPS for space coverage
            return FPSRecommender(seed=self.seed).recommend(
                batch_size, search_space, measurements, pending
            )

        matrix = _candidates_to_matrix(candidates, search_space)

        if self.strategy == "uncertainty":
            indices = uncertainty_sampling(surrogate, matrix, batch_size)
        elif self.strategy == "info_gain":
            indices = expected_information_gain(surrogate, matrix, batch_size)
        elif self.strategy == "stratified":
            indices = stratified_uncertainty(surrogate, matrix, batch_size)
        else:
            indices = uncertainty_sampling(surrogate, matrix, batch_size)

        return [candidates[int(i)] for i in indices]


class BanditRecommender(RecommenderProtocol):
    """Bandit-based recommender for noisy discrete optimization.

    Treats each discrete candidate as an arm and uses bandit algorithms
    to balance exploration and exploitation without a surrogate model.
    """

    def __init__(
        self,
        bandit_type: str = "ucb1",
        seed: int | None = None,
        c: float = 2.0,
    ):
        self.bandit_type = bandit_type
        self.seed = seed
        self.c = c
        self._bandit = None
        self._candidate_keys: list[str] = []

    def _ensure_bandit(self, n_arms: int) -> None:
        if self._bandit is None or len(self._candidate_keys) != n_arms:
            from axiom.engine.bandit import UCB1Bandit, ThompsonSamplingBandit, GaussianThompsonBandit

            if self.bandit_type == "thompson":
                self._bandit = ThompsonSamplingBandit(n_arms=n_arms)
            elif self.bandit_type == "gaussian_thompson":
                self._bandit = GaussianThompsonBandit(n_arms=n_arms)
            else:
                self._bandit = UCB1Bandit(n_arms=n_arms, c=self.c)

    def recommend(
        self,
        batch_size: int,
        search_space: SearchSpaceConfig,
        measurements: list[Measurement],
        pending: list,
        surrogate: SurrogateProtocol | None = None,
        best_value: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        candidates = _enumerate_candidates(search_space)
        candidates = self._filter_candidates(
            candidates, measurements, pending, allow_repeated=False, allow_pending=True
        )
        if len(candidates) <= batch_size:
            return candidates

        # Build candidate keys
        self._candidate_keys = [self._candidate_key(c) for c in candidates]
        self._ensure_bandit(len(candidates))

        # Update bandit with historical measurements
        target_name = None
        if measurements:
            from axiom.models.objectives import ObjectiveKind
            # We need a target name — get from first measurement
            for m in measurements:
                if m.targets:
                    target_name = list(m.targets.keys())[0]
                    break

        if target_name:
            for m in measurements:
                key = self._candidate_key(m.params)
                if key in self._candidate_keys:
                    arm = self._candidate_keys.index(key)
                    reward = float(m.targets.get(target_name, 0.0))
                    self._bandit.update(arm, reward)

        # Select arms
        selected = []
        for _ in range(batch_size):
            arm = self._bandit.select()
            selected.append(candidates[arm])

        return selected


class NaiveHybridSpaceRecommender(RecommenderProtocol):
    """Hybrid space recommender for mixed discrete + continuous spaces.

    Independently optimizes the discrete and continuous subspaces,
    then combines the best results into full-space candidates.
    """

    def __init__(
        self,
        discrete_recommender: RecommenderProtocol | None = None,
        continuous_recommender: RecommenderProtocol | None = None,
        n_continuous_samples: int = 50,
        sampling_method: str = "lhs",
        seed: int | None = None,
    ):
        self.discrete_recommender = discrete_recommender or RandomRecommender(seed=seed)
        self.continuous_recommender = continuous_recommender
        self.n_continuous_samples = n_continuous_samples
        self.sampling_method = sampling_method
        self.seed = seed

    def recommend(
        self,
        batch_size: int,
        search_space: SearchSpaceConfig,
        measurements: list[Measurement],
        pending: list,
        surrogate: SurrogateProtocol | None = None,
        best_value: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        from axiom.engine.continuous import sample_continuous

        disc_params = search_space.discrete_parameters + search_space.encoded_parameters + search_space.task_parameters
        cont_params = search_space.continuous_parameters

        # Pure continuous space
        if not disc_params:
            if self.continuous_recommender and surrogate and measurements:
                return self.continuous_recommender.recommend(
                    batch_size, search_space, measurements, pending, surrogate, best_value
                )
            # Fallback: sample continuous space
            bounds = [(p.bounds[0], p.bounds[1]) for p in cont_params if p.bounds]
            samples = sample_continuous(
                batch_size, bounds, self.sampling_method, self.seed
            )
            result = []
            for s in samples:
                cand = {}
                for i, p in enumerate(cont_params):
                    cand[p.name] = float(s[i])
                result.append(cand)
            return result

        # Pure discrete space
        if not cont_params:
            return self.discrete_recommender.recommend(
                batch_size, search_space, measurements, pending, surrogate, best_value
            )

        # Hybrid: get best discrete candidates, then optimize continuous for each
        disc_candidates = self.discrete_recommender.recommend(
            min(batch_size, 10), search_space, measurements, pending, surrogate, best_value
        )

        cont_names = [p.name for p in cont_params]
        cont_bounds = [(p.bounds[0], p.bounds[1]) for p in cont_params if p.bounds]

        if surrogate and measurements and len(measurements) >= 2:
            from axiom.engine.acquisition import acquisition_values

            best = best_value or float(np.max(surrogate.y_train_transformed))
            all_candidates = []
            all_acq = []

            for disc_cand in disc_candidates:
                cont_samples = sample_continuous(
                    self.n_continuous_samples, cont_bounds, self.sampling_method, self.seed
                )
                for s in cont_samples:
                    full = dict(disc_cand)
                    for i, name in enumerate(cont_names):
                        full[name] = float(s[i])
                    all_candidates.append(full)

            matrix = _candidates_to_matrix(all_candidates, search_space)
            mean, std = surrogate.predict(matrix)
            acq = acquisition_values(
                mean, std,
                self.continuous_recommender.acquisition if self.continuous_recommender else "ei",
                best,
                self.continuous_recommender.exploration_weight if self.continuous_recommender else 0.1,
            )

            top_indices = np.argsort(-acq)[:batch_size]
            return [all_candidates[int(i)] for i in top_indices]
        else:
            # Not enough data: sample continuous randomly for each discrete candidate
            result = []
            for disc_cand in disc_candidates:
                cont_samples = sample_continuous(
                    max(1, batch_size // len(disc_candidates)),
                    cont_bounds, self.sampling_method, self.seed
                )
                for s in cont_samples:
                    full = dict(disc_cand)
                    for i, name in enumerate(cont_names):
                        full[name] = float(s[i])
                    result.append(full)
                    if len(result) >= batch_size:
                        return result
            return result[:batch_size]


class ContinuousBayesianRecommender(RecommenderProtocol):
    """Bayesian recommender for pure continuous spaces.

    Uses differential evolution to optimize the acquisition function
    over the continuous search space.
    """

    def __init__(
        self,
        acquisition: str = "ei",
        exploration_weight: float = 0.1,
        n_restarts: int = 5,
        seed: int | None = None,
    ):
        self.acquisition = acquisition
        self.exploration_weight = exploration_weight
        self.n_restarts = n_restarts
        self.seed = seed

    def recommend(
        self,
        batch_size: int,
        search_space: SearchSpaceConfig,
        measurements: list[Measurement],
        pending: list,
        surrogate: SurrogateProtocol | None = None,
        best_value: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        from axiom.engine.continuous import optimize_continuous, sample_continuous
        from axiom.engine.acquisition import acquisition_values

        cont_params = search_space.continuous_parameters
        bounds = [(p.bounds[0], p.bounds[1]) for p in cont_params if p.bounds]
        param_names = [p.name for p in cont_params]

        if not surrogate or not measurements or len(measurements) < 2:
            samples = sample_continuous(
                batch_size, bounds, "lhs", self.seed,
                constraints=search_space.constraints, param_names=param_names,
            )
            return [
                {name: float(s[i]) for i, name in enumerate(param_names)}
                for s in samples
            ]

        best = best_value or float(np.max(surrogate.y_train_transformed))

        def neg_acq(x):
            x_2d = np.atleast_2d(x)
            mean, std = surrogate.predict(x_2d)
            val = acquisition_values(
                mean, std, self.acquisition, best, self.exploration_weight
            )
            return -float(val[0])

        results = []
        for i in range(batch_size):
            best_x, best_val = optimize_continuous(
                lambda x: -neg_acq(x),
                bounds,
                n_restarts=self.n_restarts,
                seed=self.seed + i if self.seed else None,
                constraints=search_space.constraints,
                param_names=param_names,
            )
            cand = {name: float(best_x[j]) for j, name in enumerate(param_names)}

            # Check constraints — fallback to constrained sampling if violated
            if search_space.constraints:
                if not all(con.evaluate(cand) for con in search_space.constraints):
                    samples = sample_continuous(
                        1, bounds, "lhs", self.seed,
                        constraints=search_space.constraints, param_names=param_names,
                    )
                    if len(samples) > 0:
                        cand = {name: float(samples[0][j]) for j, name in enumerate(param_names)}

            results.append(cand)

        return results


class TwoPhaseMetaRecommender(RecommenderProtocol):
    """Meta-recommender that switches between initial and main recommender.

    Uses `initial_recommender` for the first `switch_after` batches,
    then switches to `recommender`.
    """

    def __init__(
        self,
        initial_recommender: RecommenderProtocol | None = None,
        recommender: RecommenderProtocol | None = None,
        switch_after: int = 1,
    ):
        self.initial_recommender = initial_recommender or RandomRecommender()
        self.recommender = recommender or BayesianRecommender()
        self.switch_after = switch_after

    def recommend(
        self,
        batch_size: int,
        search_space: SearchSpaceConfig,
        measurements: list[Measurement],
        pending: list,
        surrogate: SurrogateProtocol | None = None,
        best_value: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        n_batches = len(measurements) // max(batch_size, 1)
        if n_batches < self.switch_after:
            return self.initial_recommender.recommend(
                batch_size, search_space, measurements, pending, surrogate, best_value
            )
        return self.recommender.recommend(
            batch_size, search_space, measurements, pending, surrogate, best_value
        )


class SequentialMetaRecommender(RecommenderProtocol):
    """Meta-recommender that cycles through a list of recommenders.

    Modes:
        - "error": Raise when exhausted.
        - "reuse_last": Keep using the last recommender.
        - "cycle": Restart from the beginning.
    """

    def __init__(
        self,
        recommenders: list[RecommenderProtocol],
        mode: str = "reuse_last",
    ):
        self.recommenders = recommenders
        self.mode = mode
        self._index = 0

    def recommend(
        self,
        batch_size: int,
        search_space: SearchSpaceConfig,
        measurements: list[Measurement],
        pending: list,
        surrogate: SurrogateProtocol | None = None,
        best_value: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        if self._index >= len(self.recommenders):
            if self.mode == "error":
                raise RuntimeError("SequentialMetaRecommender exhausted")
            elif self.mode == "reuse_last":
                idx = len(self.recommenders) - 1
            else:  # cycle
                self._index = 0
                idx = 0
        else:
            idx = self._index

        self._index += 1
        return self.recommenders[idx].recommend(
            batch_size, search_space, measurements, pending, surrogate, best_value
        )


def _enumerate_candidates(
    search_space: SearchSpaceConfig,
    n_continuous_samples: int = 1,
) -> list[dict[str, float | int | str]]:
    """Enumerate all discrete candidates from the search space.

    For continuous-only spaces, generates samples via LHS.
    For hybrid spaces, enumerates discrete combinations with continuous midpoints.
    """
    disc_params = search_space.discrete_parameters + search_space.encoded_parameters + search_space.task_parameters
    cont_params = search_space.continuous_parameters

    # Continuous-only space
    if not disc_params and cont_params:
        from axiom.engine.continuous import sample_continuous

        bounds = [(p.bounds[0], p.bounds[1]) for p in cont_params if p.bounds]
        if not bounds:
            return [{}]
        samples = sample_continuous(n_continuous_samples, bounds, "lhs")
        result = []
        for s in samples:
            cand = {}
            for i, p in enumerate(cont_params):
                cand[p.name] = float(s[i])
            result.append(cand)
        return result

    # Discrete-only or hybrid
    if not disc_params:
        return [{}]

    result: list[dict[str, float | int | str]] = [{}]
    for param in disc_params:
        new_result = []
        for existing in result:
            for val in param.values or []:
                candidate = dict(existing)
                candidate[param.name] = val
                new_result.append(candidate)
        result = new_result

    # Add continuous parameter midpoints for hybrid spaces
    if cont_params:
        final_result = []
        for cand in result:
            for p in cont_params:
                if p.bounds:
                    cand[p.name] = (p.bounds[0] + p.bounds[1]) / 2.0
            final_result.append(cand)
        result = final_result

    return result


def _candidates_to_matrix(
    candidates: list[dict[str, float | int | str]],
    search_space: SearchSpaceConfig,
) -> np.ndarray:
    """Convert candidate dicts to a numeric matrix."""
    param_names = [p.name for p in search_space.parameters]
    matrix = []
    for cand in candidates:
        row = []
        for pname in param_names:
            val = cand.get(pname, 0)
            if isinstance(val, (int, float)):
                row.append(float(val))
            else:
                param_spec = next(
                    (p for p in search_space.parameters if p.name == pname), None
                )
                if param_spec and param_spec.values:
                    try:
                        row.append(float(param_spec.values.index(val)))
                    except ValueError:
                        row.append(0.0)
                else:
                    row.append(0.0)
        matrix.append(row)
    return np.array(matrix, dtype=float)


def create_recommender(config: RecommenderConfig) -> RecommenderProtocol:
    """Factory function to create a recommender from config.

    Automatically selects the appropriate recommender based on the
    search space structure:
    - Pure continuous: ContinuousBayesianRecommender
    - Hybrid (discrete + continuous): NaiveHybridSpaceRecommender
    - Pure discrete: BayesianRecommender (or as configured)
    """
    from axiom.models.recommenders import RecommenderKind

    if config.kind == RecommenderKind.RANDOM:
        return RandomRecommender(seed=config.seed)
    elif config.kind == RecommenderKind.FPS:
        return FPSRecommender(seed=config.seed)
    elif config.kind == RecommenderKind.BAYESIAN:
        return BayesianRecommender(
            acquisition=config.acquisition,
            exploration_weight=config.exploration_weight,
            allow_repeated=config.allow_repeated,
            allow_pending=config.allow_pending,
        )
    elif config.kind == RecommenderKind.TWO_PHASE:
        return TwoPhaseMetaRecommender(
            initial_recommender=RandomRecommender(seed=config.seed),
            recommender=BayesianRecommender(
                acquisition=config.acquisition,
                exploration_weight=config.exploration_weight,
            ),
            switch_after=config.n_initial,
        )
    elif config.kind == RecommenderKind.SEQUENTIAL:
        return SequentialMetaRecommender(
            recommenders=[
                RandomRecommender(seed=config.seed),
                BayesianRecommender(
                    acquisition=config.acquisition,
                    exploration_weight=config.exploration_weight,
                ),
            ],
            mode="reuse_last",
        )
    elif config.kind == RecommenderKind.META:
        return TwoPhaseMetaRecommender(
            switch_after=config.n_initial,
        )
    else:
        return RandomRecommender(seed=config.seed)


def create_recommender_for_space(
    config: RecommenderConfig,
    search_space: SearchSpaceConfig,
) -> RecommenderProtocol:
    """Factory that selects the best recommender for the search space structure.

    Args:
        config: Recommender configuration.
        search_space: The search space to recommend from.

    Returns:
        A recommender appropriate for the space structure.
    """
    from axiom.models.recommenders import RecommenderKind

    disc_params = search_space.discrete_parameters + search_space.encoded_parameters + search_space.task_parameters
    cont_params = search_space.continuous_parameters

    is_hybrid = bool(disc_params) and bool(cont_params)
    is_continuous_only = bool(cont_params) and not disc_params

    if config.kind == RecommenderKind.RANDOM:
        return RandomRecommender(seed=config.seed)
    elif config.kind == RecommenderKind.FPS:
        if is_continuous_only:
            return RandomRecommender(seed=config.seed)
        return FPSRecommender(seed=config.seed)
    elif config.kind == RecommenderKind.BAYESIAN:
        if is_continuous_only:
            return ContinuousBayesianRecommender(
                acquisition=config.acquisition,
                exploration_weight=config.exploration_weight,
                seed=config.seed,
            )
        elif is_hybrid:
            return NaiveHybridSpaceRecommender(
                discrete_recommender=BayesianRecommender(
                    acquisition=config.acquisition,
                    exploration_weight=config.exploration_weight,
                    allow_repeated=config.allow_repeated,
                    allow_pending=config.allow_pending,
                ),
                continuous_recommender=ContinuousBayesianRecommender(
                    acquisition=config.acquisition,
                    exploration_weight=config.exploration_weight,
                    seed=config.seed,
                ),
                seed=config.seed,
            )
        return BayesianRecommender(
            acquisition=config.acquisition,
            exploration_weight=config.exploration_weight,
            allow_repeated=config.allow_repeated,
            allow_pending=config.allow_pending,
        )
    elif config.kind == RecommenderKind.TWO_PHASE:
        if is_continuous_only:
            return TwoPhaseMetaRecommender(
                initial_recommender=RandomRecommender(seed=config.seed),
                recommender=ContinuousBayesianRecommender(
                    acquisition=config.acquisition,
                    exploration_weight=config.exploration_weight,
                    seed=config.seed,
                ),
                switch_after=config.n_initial,
            )
        elif is_hybrid:
            return TwoPhaseMetaRecommender(
                initial_recommender=RandomRecommender(seed=config.seed),
                recommender=NaiveHybridSpaceRecommender(
                    discrete_recommender=BayesianRecommender(
                        acquisition=config.acquisition,
                        exploration_weight=config.exploration_weight,
                    ),
                    continuous_recommender=ContinuousBayesianRecommender(
                        acquisition=config.acquisition,
                        exploration_weight=config.exploration_weight,
                        seed=config.seed,
                    ),
                    seed=config.seed,
                ),
                switch_after=config.n_initial,
            )
        return TwoPhaseMetaRecommender(
            initial_recommender=RandomRecommender(seed=config.seed),
            recommender=BayesianRecommender(
                acquisition=config.acquisition,
                exploration_weight=config.exploration_weight,
            ),
            switch_after=config.n_initial,
        )
    elif config.kind == RecommenderKind.SEQUENTIAL:
        return SequentialMetaRecommender(
            recommenders=[
                RandomRecommender(seed=config.seed),
                BayesianRecommender(
                    acquisition=config.acquisition,
                    exploration_weight=config.exploration_weight,
                ),
            ],
            mode="reuse_last",
        )
    elif config.kind == RecommenderKind.META:
        return TwoPhaseMetaRecommender(
            switch_after=config.n_initial,
        )
    else:
        return RandomRecommender(seed=config.seed)
