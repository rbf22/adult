"""Tests for backtesting and simulation."""

import pytest
import numpy as np

from axiom.simulation import backtest, compare_configs, add_measurement_noise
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


def dummy_objective(params):
    a_val = {"x": 1.0, "y": 2.0, "z": 3.0}.get(params["a"], 0.0)
    b_val = float(params["b"])
    return {"yield": a_val + b_val}


class TestBacktest:
    def test_basic_run(self):
        config = make_config()
        result = backtest(config, dummy_objective, n_iterations=3, batch_size=2)
        assert result["n_iterations"] == 3
        assert result["n_measurements"] == 6
        assert len(result["best_values"]) == 3
        assert result["final_best"] is not None
        assert result["final_best_params"] is not None

    def test_best_improves(self):
        config = make_config()
        result = backtest(config, dummy_objective, n_iterations=5, batch_size=1)
        best_values = result["best_values"]
        # Best value should be non-decreasing
        for i in range(1, len(best_values)):
            assert best_values[i] >= best_values[i - 1]


class TestCompareConfigs:
    def test_comparison(self):
        configs = {
            "random": make_config(RecommenderKind.RANDOM, seed=42),
            "fps": make_config(RecommenderKind.FPS, seed=42),
        }
        results = compare_configs(configs, dummy_objective, n_iterations=3, batch_size=2)
        assert "random" in results
        assert "fps" in results
        assert len(results["random"]) == 1
        assert len(results["fps"]) == 1

    def test_multiple_repeats(self):
        configs = {
            "random": make_config(RecommenderKind.RANDOM, seed=42),
        }
        results = compare_configs(configs, dummy_objective, n_iterations=2, batch_size=1, n_repeats=3)
        assert len(results["random"]) == 3


class TestAddMeasurementNoise:
    def test_adds_noise(self):
        measurements = [
            {"a": "x", "yield": 10.0},
            {"a": "y", "yield": 20.0},
        ]
        noisy = add_measurement_noise(measurements, "yield", noise_std=1.0, seed=42)
        assert noisy[0]["yield"] != 10.0
        assert noisy[1]["yield"] != 20.0

    def test_zero_noise_preserves(self):
        measurements = [{"a": "x", "yield": 10.0}]
        result = add_measurement_noise(measurements, "yield", noise_std=0.0)
        assert result[0]["yield"] == 10.0
