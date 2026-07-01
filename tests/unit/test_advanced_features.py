"""Tests for transfer learning, bandit models, and active learning."""

import pytest
import numpy as np

from axiom.engine.bandit import UCB1Bandit, ThompsonSamplingBandit, GaussianThompsonBandit
from axiom.engine.active_learning import (
    uncertainty_sampling,
    expected_information_gain,
    stratified_uncertainty,
)
from axiom.engine.transfer import (
    TransferLearningConfig,
    compute_campaign_similarity,
    augment_training_data,
)
from axiom.models.parameters import ParameterSpec, ParamKind
from axiom.models.searchspace import SearchSpaceConfig
from axiom.models.targets import NumericalTarget, TargetMode
from axiom.models.objectives import ObjectiveConfig, ObjectiveKind
from axiom.models.recommenders import RecommenderConfig, RecommenderKind
from axiom.models.campaign import CampaignConfig
from axiom.engine.campaign import Campaign


class TestUCB1Bandit:
    def test_explores_all_arms(self):
        bandit = UCB1Bandit(n_arms=5)
        pulled = set()
        for _ in range(5):
            arm = bandit.select()
            pulled.add(arm)
            bandit.update(arm, 1.0)
        assert len(pulled) == 5  # all arms tried once

    def test_converges_to_best(self):
        bandit = UCB1Bandit(n_arms=3, c=0.1)
        true_values = [0.1, 0.9, 0.3]
        for _ in range(300):
            arm = bandit.select()
            bandit.update(arm, true_values[arm] + np.random.normal(0, 0.05))
        assert bandit.best_arm == 1  # arm with highest true value


class TestThompsonSamplingBandit:
    def test_converges_to_best(self):
        bandit = ThompsonSamplingBandit(n_arms=3)
        true_rates = [0.1, 0.8, 0.3]
        for _ in range(200):
            arm = bandit.select()
            reward = 1.0 if np.random.random() < true_rates[arm] else 0.0
            bandit.update(arm, reward)
        assert bandit.best_arm == 1


class TestGaussianThompsonBandit:
    def test_converges_to_best(self):
        bandit = GaussianThompsonBandit(n_arms=3, noise_var=0.1)
        true_means = [1.0, 5.0, 2.0]
        for _ in range(200):
            arm = bandit.select()
            reward = true_means[arm] + np.random.normal(0, 0.1)
            bandit.update(arm, reward)
        assert bandit.best_arm == 1


class TestActiveLearning:
    def test_uncertainty_sampling(self):
        class DummySurrogate:
            def predict(self, x):
                n = len(x)
                return np.zeros(n), np.arange(n, dtype=float)

        surrogate = DummySurrogate()
        candidates = np.random.rand(10, 2)
        indices = uncertainty_sampling(surrogate, candidates, n_samples=3)
        assert len(indices) == 3
        # Should select highest std (indices 9, 8, 7)
        assert 9 in indices

    def test_expected_information_gain(self):
        class DummySurrogate:
            def predict(self, x):
                n = len(x)
                return np.zeros(n), np.linspace(0, 1, n)

        surrogate = DummySurrogate()
        candidates = np.random.rand(5, 2)
        indices = expected_information_gain(surrogate, candidates, n_samples=2)
        assert len(indices) == 2

    def test_stratified_uncertainty(self):
        class DummySurrogate:
            def predict(self, x):
                n = len(x)
                return np.linspace(0, 10, n), np.ones(n)

        surrogate = DummySurrogate()
        candidates = np.random.rand(20, 2)
        indices = stratified_uncertainty(surrogate, candidates, n_samples=3, n_strata=3)
        assert len(indices) <= 3


class TestTransferLearning:
    def make_config(self, name="test"):
        return CampaignConfig(
            name=name,
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
                ParameterSpec(name="b", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2, 3]),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="yield", mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
        )

    def test_campaign_similarity_identical(self):
        c1 = self.make_config()
        c2 = self.make_config()
        sim = compute_campaign_similarity(c1, c2)
        assert sim == 1.0

    def test_campaign_similarity_different(self):
        c1 = self.make_config()
        c2 = CampaignConfig(
            name="other",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="c", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 1.0)),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="purity", mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM),
        )
        sim = compute_campaign_similarity(c1, c2)
        assert 0.0 <= sim < 0.5

    def test_augment_training_data(self):
        x_t = np.array([[0.0], [1.0]])
        y_t = np.array([1.0, 2.0])
        x_s = np.array([[2.0]])
        y_s = np.array([3.0])
        w_s = np.array([0.5])

        x_c, y_c, w_c = augment_training_data(x_t, y_t, x_s, y_s, w_s)
        assert x_c.shape == (3, 1)
        assert y_c.shape == (3,)
        assert w_c[0] == 1.0  # target weight
        assert w_c[2] == 0.5  # source weight

    def test_augment_no_source(self):
        x_t = np.array([[0.0], [1.0]])
        y_t = np.array([1.0, 2.0])
        x_c, y_c, w_c = augment_training_data(x_t, y_t, None, None, None)
        assert np.array_equal(x_c, x_t)
        assert np.all(w_c == 1.0)


class TestDesirabilityObjective:
    def test_scalarize_max(self):
        from axiom.models.objectives import DesirabilityObjective, DesirabilityValue

        desir = DesirabilityObjective(targets=[
            DesirabilityValue(target_name="yield", mode="max", lower=0.0, upper=10.0, weight=1.0),
        ])
        # At upper bound, desirability should be high
        d_high = desir.scalarize({"yield": 10.0})
        d_low = desir.scalarize({"yield": 0.0})
        assert d_high > d_low
        assert 0.0 < d_high <= 1.0
        assert 0.0 < d_low <= 1.0

    def test_scalarize_multi_target(self):
        from axiom.models.objectives import DesirabilityObjective, DesirabilityValue

        desir = DesirabilityObjective(targets=[
            DesirabilityValue(target_name="yield", mode="max", lower=0.0, upper=10.0, weight=1.0),
            DesirabilityValue(target_name="purity", mode="max", lower=0.0, upper=1.0, weight=1.0),
        ])
        d = desir.scalarize({"yield": 8.0, "purity": 0.9})
        assert 0.0 < d <= 1.0

    def test_campaign_with_desirability(self):
        from axiom.models.objectives import DesirabilityObjective, DesirabilityValue

        config = CampaignConfig(
            name="desir_test",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
                ParameterSpec(name="b", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2, 3]),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.DESIRABILITY,
                desirability=DesirabilityObjective(targets=[
                    DesirabilityValue(target_name="yield", mode="max", lower=0.0, upper=10.0),
                    DesirabilityValue(target_name="purity", mode="max", lower=0.0, upper=1.0),
                ]),
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
        )
        campaign = Campaign(config)
        recs = campaign.recommend(batch_size=2)
        assert len(recs) == 2

        campaign.add_measurements([
            {"a": "x", "b": 1, "yield": 5.0, "purity": 0.8},
            {"a": "y", "b": 2, "yield": 8.0, "purity": 0.9},
        ])
        assert campaign.best_value is not None
        assert campaign.best_params is not None
