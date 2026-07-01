"""Tests for EHVI, Thompson sampling, new recommenders, transfer learning, and validation."""

import pytest
import numpy as np

from axiom.engine.acquisition import (
    thompson_sampling,
    expected_hypervolume_improvement,
    score_candidates,
)
from axiom.engine.recommender import (
    PAMClusteringRecommender,
    GMMClusteringRecommender,
    ActiveLearningRecommender,
    BanditRecommender,
)
from axiom.engine.campaign import Campaign
from axiom.models.parameters import ParameterSpec, ParamKind
from axiom.models.searchspace import SearchSpaceConfig
from axiom.models.targets import NumericalTarget, TargetMode
from axiom.models.objectives import ObjectiveConfig, ObjectiveKind
from axiom.models.recommenders import RecommenderConfig, RecommenderKind
from axiom.models.campaign import CampaignConfig


def make_search_space():
    return SearchSpaceConfig(parameters=[
        ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
        ParameterSpec(name="b", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2, 3]),
    ])


def make_config(kind=RecommenderKind.RANDOM, seed=42):
    return CampaignConfig(
        name="test",
        search_space=make_search_space(),
        objective=ObjectiveConfig(
            kind=ObjectiveKind.SINGLE,
            target=NumericalTarget(name="yield", mode=TargetMode.MAX),
        ),
        recommender=RecommenderConfig(kind=kind, seed=seed, batch_size=2),
    )


class TestThompsonSampling:
    def test_basic(self):
        mean = np.array([1.0, 2.0, 3.0])
        std = np.array([0.1, 0.2, 0.3])
        result = thompson_sampling(mean, std, seed=42)
        assert result.shape == (3,)

    def test_reproducible(self):
        mean = np.array([1.0, 2.0])
        std = np.array([0.5, 0.5])
        r1 = thompson_sampling(mean, std, seed=42)
        r2 = thompson_sampling(mean, std, seed=42)
        np.testing.assert_allclose(r1, r2)

    def test_in_score_candidates(self):
        mean = np.array([1.0, 3.0, 2.0])
        std = np.array([0.1, 0.1, 0.1])
        indices, scores = score_candidates(mean, std, "ts", 1.5, seed=42)
        assert len(indices) == 3
        assert len(scores) == 3


class TestEHVI:
    def test_2d(self):
        means = np.array([[3.0, 3.0], [1.0, 1.0]])
        stds = np.array([[0.1, 0.1], [0.1, 0.1]])
        pareto = np.array([[2.0, 2.0]])
        ref = np.array([0.0, 0.0])
        ehvi = expected_hypervolume_improvement(means, stds, pareto, ref)
        assert ehvi.shape == (2,)
        # Point at [3,3] should have higher EHVI than [1,1]
        assert ehvi[0] >= ehvi[1]

    def test_requires_2_objectives(self):
        means = np.array([[1.0]])
        stds = np.array([[0.1]])
        pareto = np.array([[2.0]])
        ref = np.array([0.0])
        with pytest.raises(ValueError):
            expected_hypervolume_improvement(means, stds, pareto, ref)


class TestGMMClusteringRecommender:
    def test_basic(self):
        ss = make_search_space()
        rec = GMMClusteringRecommender(seed=42)
        result = rec.recommend(batch_size=3, search_space=ss, measurements=[], pending=[])
        assert len(result) <= 3
        assert all("a" in c and "b" in c for c in result)


class TestActiveLearningRecommender:
    def test_no_surrogate_falls_back(self):
        ss = make_search_space()
        rec = ActiveLearningRecommender(strategy="uncertainty", seed=42)
        result = rec.recommend(batch_size=2, search_space=ss, measurements=[], pending=[])
        assert len(result) == 2

    def test_with_surrogate(self):
        from axiom.engine.surrogate import GPSurrogate

        ss = make_search_space()
        gp = GPSurrogate()
        x = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        y = np.array([1.0, 2.0, 3.0])
        gp.fit(x, y)

        rec = ActiveLearningRecommender(strategy="uncertainty", seed=42)
        result = rec.recommend(
            batch_size=2, search_space=ss, measurements=[], pending=[], surrogate=gp
        )
        assert len(result) == 2


class TestBanditRecommender:
    def test_basic(self):
        ss = make_search_space()
        rec = BanditRecommender(bandit_type="ucb1", seed=42)
        result = rec.recommend(batch_size=2, search_space=ss, measurements=[], pending=[])
        assert len(result) == 2

    def test_with_measurements(self):
        from axiom.models.campaign import Measurement

        ss = make_search_space()
        measurements = [
            Measurement(params={"a": "x", "b": 1}, targets={"yield": 5.0}),
            Measurement(params={"a": "y", "b": 2}, targets={"yield": 8.0}),
        ]
        rec = BanditRecommender(bandit_type="ucb1", seed=42)
        result = rec.recommend(
            batch_size=2, search_space=ss, measurements=measurements, pending=[]
        )
        assert len(result) == 2


class TestTransferLearningInCampaign:
    def test_add_transfer_source(self):
        config = make_config()
        campaign = Campaign(config)
        source = Campaign(make_config())
        campaign.add_transfer_source(source, weight=0.3)
        assert len(campaign._transfer_sources) == 1

    def test_transfer_doesnt_break_recommend(self):
        config = make_config()
        campaign = Campaign(config)
        source = Campaign(make_config())

        # Add some data to source
        source.add_measurements([
            {"a": "x", "b": 1, "yield": 5.0},
            {"a": "y", "b": 2, "yield": 8.0},
        ])

        campaign.add_transfer_source(source, weight=0.3)
        recs = campaign.recommend(batch_size=2)
        assert len(recs) == 2


class TestMeasurementValidation:
    def test_valid_measurement(self):
        config = make_config()
        campaign = Campaign(config)
        assert campaign.validate_measurement({"a": "x", "b": 1, "yield": 5.0})

    def test_invalid_categorical(self):
        config = make_config()
        campaign = Campaign(config)
        assert not campaign.validate_measurement({"a": "w", "b": 1, "yield": 5.0})

    def test_invalid_continuous(self):
        config = CampaignConfig(
            name="cont_test",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="x", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 10.0)),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="yield", mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
        )
        campaign = Campaign(config)
        assert campaign.validate_measurement({"x": 5.0, "yield": 1.0})
        assert not campaign.validate_measurement({"x": 15.0, "yield": 1.0})

    def test_unknown_parameter(self):
        config = make_config()
        campaign = Campaign(config)
        assert not campaign.validate_measurement({"a": "x", "b": 1, "c": 99, "yield": 5.0})
