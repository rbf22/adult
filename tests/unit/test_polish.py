"""Tests for polish features: TaskParameter, DataFrame, metadata, convenience constructors, etc."""

import pytest
import numpy as np
from datetime import datetime, timedelta, timezone

from axiom.engine.campaign import Campaign
from axiom.models.parameters import ParameterSpec, ParamKind
from axiom.models.searchspace import SearchSpaceConfig
from axiom.models.targets import NumericalTarget, TargetMode
from axiom.models.objectives import ObjectiveConfig, ObjectiveKind
from axiom.models.recommenders import RecommenderConfig, RecommenderKind
from axiom.models.campaign import CampaignConfig, Measurement, PendingExperiment
from axiom.models.constraints import ConstraintSpec, ConstraintKind


class TestTaskParameter:
    def test_basic(self):
        p = ParameterSpec(name="task", kind=ParamKind.TASK, values=["A", "B", "C"])
        assert p.is_task
        assert p.active_task_values == ["A", "B", "C"]

    def test_active_values(self):
        p = ParameterSpec(
            name="task", kind=ParamKind.TASK,
            values=["A", "B", "C"], active_values=["A", "B"],
        )
        assert p.active_task_values == ["A", "B"]

    def test_requires_values(self):
        with pytest.raises(ValueError):
            ParameterSpec(name="task", kind=ParamKind.TASK)

    def test_in_search_space(self):
        ss = SearchSpaceConfig(parameters=[
            ParameterSpec(name="task", kind=ParamKind.TASK, values=["A", "B"]),
            ParameterSpec(name="x", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2]),
        ])
        assert len(ss.task_parameters) == 1
        assert ss.task_parameters[0].name == "task"


class TestMeasurementMetadata:
    def test_metadata_default_empty(self):
        m = Measurement(params={"a": 1}, targets={"y": 5.0})
        assert m.metadata == {}

    def test_metadata_set(self):
        m = Measurement(
            params={"a": 1}, targets={"y": 5.0},
            metadata={"operator": "alice", "batch": "B1"},
        )
        assert m.metadata["operator"] == "alice"


class TestPendingExpiry:
    def test_expire_pending(self):
        now = datetime.now(timezone.utc)
        expired_time = (now - timedelta(seconds=60)).isoformat()
        future_time = (now + timedelta(seconds=60)).isoformat()

        config = CampaignConfig(
            name="expiry_test",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y"]),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="y", mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
        )
        campaign = Campaign(config)
        campaign.state.pending = [
            PendingExperiment(params={"a": "x"}, expires_at=expired_time),
            PendingExperiment(params={"a": "y"}, expires_at=future_time),
        ]
        n_expired = campaign.expire_pending()
        assert n_expired == 1
        assert len(campaign.state.pending) == 1
        assert campaign.state.pending[0].params["a"] == "y"

    def test_no_expiry_when_none_set(self):
        config = CampaignConfig(
            name="expiry_test2",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y"]),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="y", mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
        )
        campaign = Campaign(config)
        campaign.state.pending = [
            PendingExperiment(params={"a": "x"}),
        ]
        assert campaign.expire_pending() == 0
        assert len(campaign.state.pending) == 1


class TestClearMeasurements:
    def test_clear(self):
        config = CampaignConfig(
            name="clear_test",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="y", mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
        )
        campaign = Campaign(config)
        campaign.add_measurements([
            {"a": "x", "y": 5.0},
            {"a": "y", "y": 8.0},
        ])
        assert campaign.n_measurements == 2
        assert campaign.best_value == 8.0

        campaign.clear_measurements()
        assert campaign.n_measurements == 0
        assert campaign.best_value is None
        assert campaign.best_params is None
        assert campaign.iteration == 0


class TestDataFrameExport:
    def test_to_dataframe(self):
        config = CampaignConfig(
            name="df_test",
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
        campaign = Campaign(config)
        campaign.add_measurements([
            {"a": "x", "b": 1, "yield": 5.0},
            {"a": "y", "b": 2, "yield": 8.0},
        ])

        df = campaign.to_dataframe()
        assert df.shape[0] == 2
        assert "a" in df.columns
        assert "b" in df.columns
        assert "yield" in df.columns
        assert "timestamp" in df.columns

    def test_to_dataframe_empty(self):
        config = CampaignConfig(
            name="df_empty",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y"]),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="y", mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
        )
        campaign = Campaign(config)
        df = campaign.to_dataframe()
        assert df.shape[0] == 0
        assert "a" in df.columns
        assert "y" in df.columns

    def test_from_dataframe_roundtrip(self):
        config = CampaignConfig(
            name="df_roundtrip",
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
        campaign = Campaign(config)
        campaign.add_measurements([
            {"a": "x", "b": 1, "yield": 5.0},
            {"a": "y", "b": 2, "yield": 8.0},
        ])
        df = campaign.to_dataframe()

        # Create new campaign and import
        campaign2 = Campaign(config)
        campaign2.from_dataframe(df)
        assert campaign2.n_measurements == 2
        assert campaign2.best_value == 8.0


class TestConvenienceConstructors:
    def test_maximize(self):
        campaign = Campaign.maximize(
            name="max_test",
            parameters=[
                ParameterSpec(name="x", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2, 3]),
            ],
            target_name="output",
        )
        assert campaign.config.name == "max_test"
        assert campaign.config.objective.kind == ObjectiveKind.SINGLE
        targets = campaign.config.objective.get_targets()
        assert targets[0].name == "output"
        assert targets[0].mode == TargetMode.MAX

    def test_minimize(self):
        campaign = Campaign.minimize(
            name="min_test",
            parameters=[
                ParameterSpec(name="x", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 10.0)),
            ],
            target_name="error",
            recommender_kind=RecommenderKind.RANDOM,
            seed=42,
        )
        assert campaign.config.name == "min_test"
        targets = campaign.config.objective.get_targets()
        assert targets[0].name == "error"
        assert targets[0].mode == TargetMode.MIN

    def test_maximize_recommends(self):
        campaign = Campaign.maximize(
            name="max_recs",
            parameters=[
                ParameterSpec(name="x", kind=ParamKind.CATEGORICAL, values=["a", "b", "c"]),
            ],
            recommender_kind=RecommenderKind.RANDOM,
            seed=42,
        )
        recs = campaign.recommend(batch_size=2)
        assert len(recs) == 2


class TestConstraintValidation:
    def test_valid_constraint(self):
        ss = SearchSpaceConfig(parameters=[
            ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y"]),
            ParameterSpec(name="b", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2]),
        ], constraints=[
            ConstraintSpec(kind=ConstraintKind.EXCLUDE, parameters=["a", "b"],
                          data={"combinations": [["x", 2]]}),
        ])
        assert len(ss.constraints) == 1

    def test_invalid_constraint_param(self):
        with pytest.raises(ValueError, match="unknown parameter"):
            SearchSpaceConfig(parameters=[
                ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y"]),
            ], constraints=[
                ConstraintSpec(kind=ConstraintKind.EXCLUDE, parameters=["a", "z"]),
            ])


class TestAcquisitionObjectiveCompatibility:
    def test_pareto_with_ei_warns(self, caplog):
        import logging

        config = CampaignConfig(
            name="compat_test",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.PARETO,
                targets=[
                    NumericalTarget(name="y1", mode=TargetMode.MAX),
                    NumericalTarget(name="y2", mode=TargetMode.MAX),
                ],
            ),
            recommender=RecommenderConfig(
                kind=RecommenderKind.BAYESIAN, acquisition="ei", seed=42,
            ),
        )
        campaign = Campaign(config)
        campaign.add_measurements([
            {"a": "x", "y1": 1.0, "y2": 2.0},
            {"a": "y", "y1": 3.0, "y2": 1.0},
            {"a": "z", "y1": 2.0, "y2": 3.0},
        ])

        with caplog.at_level(logging.WARNING, logger="axiom.campaign"):
            campaign.recommend(batch_size=1)
        assert any("Pareto" in r.message for r in caplog.records)


class TestNestedRecommenderConfig:
    def test_initial_recommender_field(self):
        initial = RecommenderConfig(kind=RecommenderKind.RANDOM, seed=99)
        main = RecommenderConfig(
            kind=RecommenderKind.BAYESIAN,
            initial_recommender=initial,
        )
        assert main.initial_recommender is not None
        assert main.initial_recommender.kind == RecommenderKind.RANDOM

    def test_default_none(self):
        config = RecommenderConfig(kind=RecommenderKind.BAYESIAN)
        assert config.initial_recommender is None
