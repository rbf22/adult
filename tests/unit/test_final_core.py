"""Tests for multi-target surrogates, batch diversity, deduplication, from_dict/to_dict, subspace."""

import pytest
import numpy as np

from axiom.engine.campaign import Campaign
from axiom.engine.surrogate import MultiTargetSurrogate, GPSurrogate
from axiom.models.parameters import ParameterSpec, ParamKind
from axiom.models.searchspace import SearchSpaceConfig
from axiom.models.targets import NumericalTarget, TargetMode
from axiom.models.objectives import ObjectiveConfig, ObjectiveKind
from axiom.models.recommenders import RecommenderConfig, RecommenderKind
from axiom.models.campaign import CampaignConfig


def make_config(kind=RecommenderKind.RANDOM, seed=42):
    return CampaignConfig(
        name="test",
        search_space=SearchSpaceConfig(parameters=[
            ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
            ParameterSpec(name="b", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2, 3]),
        ]),
        objective=ObjectiveConfig(
            kind=ObjectiveKind.SINGLE,
            target=NumericalTarget(name="yield", mode=TargetMode.MAX),
        ),
        recommender=RecommenderConfig(kind=kind, seed=seed, batch_size=2),
    )


class TestMultiTargetSurrogate:
    def test_fit_predict_multi(self):
        mt = MultiTargetSurrogate()
        x = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        y_dict = {
            "yield": np.array([1.0, 2.0, 3.0, 4.0]),
            "purity": np.array([0.5, 0.6, 0.7, 0.8]),
        }
        mt.fit_multi(x, y_dict)
        assert mt.is_fitted
        assert set(mt.target_names) == {"yield", "purity"}

        means, stds = mt.predict_multi(np.array([[1.5, 1.5]]))
        assert means.shape == (1, 2)
        assert stds.shape == (1, 2)

    def test_handles_missing_targets(self):
        mt = MultiTargetSurrogate()
        x = np.array([[0.0], [1.0], [2.0]])
        y_dict = {
            "t1": np.array([1.0, 2.0, 3.0]),
            "t2": np.array([float("nan"), float("nan"), float("nan")]),
        }
        mt.fit_multi(x, y_dict)
        means, stds = mt.predict_multi(np.array([[1.5]]))
        assert means.shape == (1, 2)
        # t2 surrogate should be None, so predictions are 0
        assert means[0, 1] == 0.0


class TestBatchDiversity:
    def test_batch_diversity_bayesian(self):
        config = CampaignConfig(
            name="diversity_test",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
                ParameterSpec(name="b", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2, 3]),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="yield", mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(
                kind=RecommenderKind.BAYESIAN, seed=42, batch_size=3,
                n_initial=2,
            ),
        )
        campaign = Campaign(config)
        campaign.add_measurements([
            {"a": "x", "b": 1, "yield": 1.0},
            {"a": "y", "b": 2, "yield": 2.0},
            {"a": "z", "b": 3, "yield": 3.0},
        ])
        recs = campaign.recommend(batch_size=3)
        assert len(recs) == 3
        # Check that recommendations are diverse (not all the same)
        keys = set()
        for r in recs:
            keys.add(f"{r['a']}_{r['b']}")
        assert len(keys) > 1  # at least 2 unique recommendations


class TestMeasurementDeduplication:
    def test_duplicate_averages(self):
        config = make_config()
        campaign = Campaign(config)
        campaign.add_measurements([
            {"a": "x", "b": 1, "yield": 5.0},
        ])
        campaign.add_measurements([
            {"a": "x", "b": 1, "yield": 7.0},
        ])
        # Should have 1 measurement with averaged yield = 6.0
        assert len(campaign.state.measurements) == 1
        assert campaign.state.measurements[0].targets["yield"] == 6.0

    def test_non_duplicate_kept_separate(self):
        config = make_config()
        campaign = Campaign(config)
        campaign.add_measurements([
            {"a": "x", "b": 1, "yield": 5.0},
            {"a": "y", "b": 2, "yield": 8.0},
        ])
        assert len(campaign.state.measurements) == 2


class TestCampaignSerialization:
    def test_to_dict_from_dict_roundtrip(self):
        config = make_config()
        campaign = Campaign(config)
        campaign.add_measurements([
            {"a": "x", "b": 1, "yield": 5.0},
            {"a": "y", "b": 2, "yield": 8.0},
        ])

        d = campaign.to_dict()
        assert "config" in d
        assert "state" in d

        restored = Campaign.from_dict(d)
        assert restored.config.name == "test"
        assert len(restored.state.measurements) == 2
        assert restored.best_value == 8.0


class TestSubspaceRestriction:
    def test_restrict_by_parameter_names(self):
        config = make_config()
        campaign = Campaign(config)
        restricted = campaign.restrict_subspace(parameter_names=["a"])
        assert len(restricted.parameters) == 1
        assert restricted.parameters[0].name == "a"

    def test_restrict_by_fixed_values(self):
        config = make_config()
        campaign = Campaign(config)
        restricted = campaign.restrict_subspace(fixed_values={"a": "x"})
        assert len(restricted.parameters) == 1
        assert restricted.parameters[0].name == "b"

    def test_restrict_both(self):
        config = make_config()
        campaign = Campaign(config)
        restricted = campaign.restrict_subspace(
            parameter_names=["a", "b"],
            fixed_values={"a": "x"},
        )
        assert len(restricted.parameters) == 1
        assert restricted.parameters[0].name == "b"


class TestAutoPending:
    def test_recommend_auto_marks_pending(self):
        config = make_config()
        campaign = Campaign(config)
        recs = campaign.recommend(batch_size=2)
        assert len(recs) == 2
        # Should have auto-marked as pending
        assert len(campaign.state.pending) == 2


class TestParetoMultiTarget:
    def test_pareto_campaign_fits_multi_target(self):
        config = CampaignConfig(
            name="pareto_test",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
                ParameterSpec(name="b", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2, 3]),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.PARETO,
                targets=[
                    NumericalTarget(name="yield", mode=TargetMode.MAX),
                    NumericalTarget(name="purity", mode=TargetMode.MAX),
                ],
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42, batch_size=2),
        )
        campaign = Campaign(config)
        campaign.add_measurements([
            {"a": "x", "b": 1, "yield": 5.0, "purity": 0.8},
            {"a": "y", "b": 2, "yield": 8.0, "purity": 0.6},
            {"a": "z", "b": 3, "yield": 6.0, "purity": 0.9},
        ])

        # Should fit multi-target surrogate
        campaign._fit_surrogate()
        assert campaign._multi_target_surrogate is not None
        assert campaign._multi_target_surrogate.is_fitted
        assert set(campaign._multi_target_surrogate.target_names) == {"yield", "purity"}
