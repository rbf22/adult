"""Unit tests for the Campaign engine (recommend + add_measurements loop)."""

import pytest

from axiom import (
    Campaign,
    CampaignConfig,
    ParameterSpec,
    ParamKind,
    SearchSpaceConfig,
    ObjectiveConfig,
    NumericalTarget,
    TargetMode,
    RecommenderConfig,
    RecommenderKind,
)


def make_simple_campaign():
    return Campaign(CampaignConfig(
        name="test",
        search_space=SearchSpaceConfig(parameters=[
            ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
            ParameterSpec(name="b", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2, 3, 4]),
        ]),
        objective=ObjectiveConfig(
            kind="single",
            target=NumericalTarget(name="yield", mode=TargetMode.MAX),
        ),
        recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, n_initial=3, seed=42),
    ))


class TestCampaign:
    def test_create_campaign(self):
        c = make_simple_campaign()
        assert c.config.name == "test"
        assert c.iteration == 0
        assert c.n_measurements == 0
        assert c.best_value is None

    def test_random_recommend(self):
        c = make_simple_campaign()
        recs = c.recommend(batch_size=3)
        assert len(recs) == 3
        for r in recs:
            assert "a" in r
            assert "b" in r

    def test_add_measurements(self):
        c = make_simple_campaign()
        c.add_measurements([
            {"a": "x", "b": 1, "yield": 10.0},
            {"a": "y", "b": 2, "yield": 20.0},
        ])
        assert c.n_measurements == 2
        assert c.iteration == 1
        assert c.best_value == 20.0
        assert c.best_params is not None

    def test_recommend_after_measurements(self):
        c = make_simple_campaign()
        # Add enough for initial phase
        c.add_measurements([
            {"a": "x", "b": 1, "yield": 10.0},
            {"a": "y", "b": 2, "yield": 20.0},
            {"a": "z", "b": 3, "yield": 15.0},
        ])
        # Now should use bayesian (or fallback to random if no GP)
        recs = c.recommend(batch_size=2)
        assert len(recs) <= 2

    def test_mark_pending(self):
        c = make_simple_campaign()
        c.mark_pending([{"a": "x", "b": 1}])
        assert len(c.state.pending) == 1

    def test_clear_pending(self):
        c = make_simple_campaign()
        c.mark_pending([{"a": "x", "b": 1}, {"a": "y", "b": 2}])
        assert len(c.state.pending) == 2
        c.clear_pending()
        assert len(c.state.pending) == 0

    def test_summary(self):
        c = make_simple_campaign()
        c.add_measurements([{"a": "x", "b": 1, "yield": 10.0}])
        s = c.summary()
        assert s["name"] == "test"
        assert s["n_measurements"] == 1
        assert s["best_value"] == 10.0

    def test_campaign_state_serialization(self):
        from axiom.serialization import serialize_campaign, deserialize_campaign

        c = make_simple_campaign()
        c.add_measurements([{"a": "x", "b": 1, "yield": 10.0}])

        json_str = serialize_campaign(c.state)
        restored = deserialize_campaign(json_str)
        assert restored.config.name == "test"
        assert len(restored.measurements) == 1
