"""Unit tests for Pydantic v2 domain models."""

import pytest
from pydantic import ValidationError

from axiom.models import (
    ParameterSpec,
    ParamKind,
    SearchSpaceConfig,
    NumericalTarget,
    TargetMode,
    ObjectiveConfig,
    ObjectiveKind,
    ConstraintSpec,
    ConstraintKind,
    ConstraintOperator,
    SurrogateConfig,
    SurrogateKind,
    RecommenderConfig,
    RecommenderKind,
    CampaignConfig,
    CampaignState,
    Measurement,
)


class TestParameterSpec:
    def test_continuous_parameter(self):
        p = ParameterSpec(name="temp", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 100.0))
        assert p.name == "temp"
        assert p.is_continuous
        assert not p.is_discrete
        assert p.bounds == (0.0, 100.0)

    def test_continuous_requires_bounds(self):
        with pytest.raises(ValidationError):
            ParameterSpec(name="temp", kind=ParamKind.NUMERICAL_CONTINUOUS)

    def test_continuous_invalid_bounds(self):
        with pytest.raises(ValidationError):
            ParameterSpec(name="temp", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(100.0, 0.0))

    def test_categorical_parameter(self):
        p = ParameterSpec(name="cat", kind=ParamKind.CATEGORICAL, values=["A", "B", "C"])
        assert p.is_discrete
        assert p.n_categories == 3

    def test_categorical_requires_values(self):
        with pytest.raises(ValidationError):
            ParameterSpec(name="cat", kind=ParamKind.CATEGORICAL)

    def test_encoded_requires_encoder(self):
        with pytest.raises(ValidationError):
            ParameterSpec(name="mol", kind=ParamKind.ENCODED)

    def test_encoded_with_encoder(self):
        p = ParameterSpec(
            name="mol",
            kind=ParamKind.ENCODED,
            encoder="smiles_morgan",
            data={"A": "COC", "B": "CCC"},
        )
        assert p.encoder == "smiles_morgan"

    def test_discrete_parameter(self):
        p = ParameterSpec(name="n", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2, 3])
        assert p.is_discrete
        assert p.n_categories == 3


class TestSearchSpaceConfig:
    def test_basic_search_space(self):
        ss = SearchSpaceConfig(parameters=[
            ParameterSpec(name="a", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 1.0)),
            ParameterSpec(name="b", kind=ParamKind.CATEGORICAL, values=["x", "y"]),
        ])
        assert len(ss.parameters) == 2
        assert ss.parameter_names == ["a", "b"]
        assert ss.n_discrete_candidates == 2

    def test_duplicate_names_rejected(self):
        with pytest.raises(ValidationError):
            SearchSpaceConfig(parameters=[
                ParameterSpec(name="x", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 1.0)),
                ParameterSpec(name="x", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 1.0)),
            ])

    def test_no_discrete_params(self):
        ss = SearchSpaceConfig(parameters=[
            ParameterSpec(name="x", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 1.0)),
        ])
        assert ss.n_discrete_candidates == 1

    def test_multiple_discrete(self):
        ss = SearchSpaceConfig(parameters=[
            ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
            ParameterSpec(name="b", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2]),
        ])
        assert ss.n_discrete_candidates == 6


class TestNumericalTarget:
    def test_max_mode(self):
        t = NumericalTarget(name="yield", mode=TargetMode.MAX)
        assert t.transform(5.0) == 5.0
        assert t.inverse_transform(5.0) == 5.0

    def test_min_mode(self):
        t = NumericalTarget(name="impurity", mode=TargetMode.MIN)
        assert t.transform(5.0) == -5.0
        assert t.inverse_transform(-5.0) == 5.0

    def test_match_mode(self):
        t = NumericalTarget(name="ph", mode=TargetMode.MATCH, target_value=7.0)
        assert t.transform(7.0) == 0.0
        assert t.transform(8.0) == -1.0
        assert t.transform(6.0) == -1.0


class TestObjectiveConfig:
    def test_single_objective(self):
        obj = ObjectiveConfig(
            kind=ObjectiveKind.SINGLE,
            target=NumericalTarget(name="yield", mode=TargetMode.MAX),
        )
        targets = obj.get_targets()
        assert len(targets) == 1
        assert targets[0].name == "yield"

    def test_pareto_objective(self):
        obj = ObjectiveConfig(
            kind=ObjectiveKind.PARETO,
            targets=[
                NumericalTarget(name="yield", mode=TargetMode.MAX),
                NumericalTarget(name="purity", mode=TargetMode.MAX),
            ],
        )
        targets = obj.get_targets()
        assert len(targets) == 2

    def test_single_requires_target(self):
        obj = ObjectiveConfig(kind=ObjectiveKind.SINGLE)
        with pytest.raises(ValueError):
            obj.get_targets()


class TestConstraintSpec:
    def test_exclude_constraint(self):
        c = ConstraintSpec(
            kind=ConstraintKind.EXCLUDE,
            parameters=["a"],
            values={"a": ["x"]},
        )
        assert c.evaluate({"a": "x"}) is False
        assert c.evaluate({"a": "y"}) is True

    def test_sum_constraint(self):
        c = ConstraintSpec(
            kind=ConstraintKind.SUM,
            parameters=["a", "b"],
            operator=ConstraintOperator.LE,
            threshold=10.0,
        )
        assert c.evaluate({"a": 3.0, "b": 5.0}) is True  # 8 <= 10
        assert c.evaluate({"a": 6.0, "b": 6.0}) is False  # 12 > 10


class TestCampaignConfig:
    def test_campaign_config(self):
        config = CampaignConfig(
            name="test",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="x", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 1.0)),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="y", mode=TargetMode.MAX),
            ),
        )
        assert config.name == "test"
        assert config.recommender.kind == RecommenderKind.BAYESIAN
        assert config.surrogate.kind == SurrogateKind.GP

    def test_campaign_state(self):
        config = CampaignConfig(
            name="test",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="x", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 1.0)),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="y", mode=TargetMode.MAX),
            ),
        )
        state = CampaignState(config=config)
        assert state.id is not None
        assert state.iteration == 0
        assert state.best_value is None
        assert len(state.measurements) == 0


class TestSerialization:
    def test_campaign_state_serialize_deserialize(self):
        from axiom.serialization import serialize_campaign, deserialize_campaign

        config = CampaignConfig(
            name="test",
            search_space=SearchSpaceConfig(parameters=[
                ParameterSpec(name="x", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 1.0)),
            ]),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="y", mode=TargetMode.MAX),
            ),
        )
        state = CampaignState(config=config)
        state.measurements.append(
            Measurement(params={"x": 0.5}, targets={"y": 1.2})
        )

        json_str = serialize_campaign(state)
        restored = deserialize_campaign(json_str)

        assert restored.config.name == "test"
        assert len(restored.measurements) == 1
        assert restored.measurements[0].targets["y"] == 1.2
