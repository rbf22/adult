"""Tests for visualization, benchmarking, multi-fidelity, async batch, and tracking."""

import pytest
import numpy as np
import asyncio
from pathlib import Path

from axiom.engine.benchmark import (
    Branin, Hartmann3, Hartmann6, Ackley, Rosenbrock, Sphere,
    Rastrigin, SixHumpCamel, GoldsteinPrice, Beale,
    list_benchmarks, get_benchmark, benchmark_campaign,
)
from axiom.engine.multi_fidelity import (
    FidelityLevel, MultiFidelitySurrogate, CostAwareAcquisition,
    MultiFidelityRecommender, run_multi_fidelity_campaign,
)
from axiom.engine.async_batch import (
    AsyncBatchRunner, ExperimentResult, run_campaign_async,
)
from axiom.engine.tracking import CallbackTracker, TrackingMixin
from axiom.engine.convergence import ConvergenceDetector
from axiom.engine.campaign import Campaign
from axiom.models.parameters import ParameterSpec, ParamKind
from axiom.models.searchspace import SearchSpaceConfig
from axiom.models.targets import NumericalTarget, TargetMode
from axiom.models.objectives import ObjectiveConfig, ObjectiveKind
from axiom.models.recommenders import RecommenderConfig, RecommenderKind
from axiom.models.surrogates import SurrogateConfig, SurrogateKind
from axiom.models.campaign import CampaignConfig


def make_cont_config(name="test", seed=42):
    return CampaignConfig(
        name=name,
        search_space=SearchSpaceConfig(parameters=[
            ParameterSpec(name="x1", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=[0.0, 5.0]),
            ParameterSpec(name="x2", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=[0.0, 5.0]),
        ]),
        objective=ObjectiveConfig(
            kind=ObjectiveKind.SINGLE,
            target=NumericalTarget(name="y", mode=TargetMode.MIN),
        ),
        recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=seed),
    )


# ── Visualization Tests ────────────────────────────────────────────

class TestVisualization:
    def test_plot_convergence_data_only(self):
        """Test convergence plot returns data when matplotlib absent."""
        from axiom.engine.visualization import plot_convergence
        result = plot_convergence([1.0, 2.0, 3.0, 4.0, 5.0])
        # Should return either a Figure or a dict with data
        if isinstance(result, dict):
            assert result["type"] == "convergence"
            assert result["best_values"] == [1.0, 2.0, 3.0, 4.0, 5.0]
        else:
            # matplotlib Figure
            assert result is not None

    def test_plot_convergence_from_campaign(self):
        """Test convergence plot from a campaign."""
        from axiom.engine.visualization import plot_convergence_from_campaign

        config = make_cont_config("viz_test")
        campaign = Campaign(config)
        campaign.add_measurements([{"x1": 1.0, "x2": 2.0, "y": 5.0}])
        campaign.add_measurements([{"x1": 2.0, "x2": 1.0, "y": 3.0}])
        campaign.add_measurements([{"x1": 3.0, "x2": 0.5, "y": 1.0}])

        result = plot_convergence_from_campaign(campaign)
        assert result is not None

    def test_plot_pareto_front(self):
        """Test Pareto front plot."""
        from axiom.engine.visualization import plot_pareto_front

        points = np.array([
            [1.0, 5.0], [2.0, 3.0], [3.0, 1.0], [5.0, 0.5], [0.5, 6.0]
        ])
        result = plot_pareto_front(points, target_names=["t1", "t2"])
        assert result is not None

    def test_plot_pareto_front_3d(self):
        """Test 3D Pareto front plot."""
        from axiom.engine.visualization import plot_pareto_front

        points = np.random.rand(10, 3)
        result = plot_pareto_front(points, target_names=["a", "b", "c"])
        assert result is not None

    def test_plot_acquisition_landscape_1d(self):
        """Test 1D acquisition landscape plot."""
        from axiom.engine.visualization import plot_acquisition_landscape
        from axiom.engine.surrogate import GPSurrogate

        surrogate = GPSurrogate()
        x = np.random.rand(10, 1) * 5
        y = np.sin(x.ravel())
        surrogate.fit(x, y)

        result = plot_acquisition_landscape(
            surrogate, bounds=[(0.0, 5.0)], acquisition="ei",
            best_value=1.0, n_grid=20,
        )
        assert result is not None

    def test_plot_acquisition_landscape_2d(self):
        """Test 2D acquisition landscape plot."""
        from axiom.engine.visualization import plot_acquisition_landscape
        from axiom.engine.surrogate import GPSurrogate

        surrogate = GPSurrogate()
        x = np.random.rand(15, 2) * 5
        y = np.sum(x, axis=1)
        surrogate.fit(x, y)

        result = plot_acquisition_landscape(
            surrogate, bounds=[(0.0, 5.0), (0.0, 5.0)], acquisition="ucb",
            best_value=10.0, n_grid=15,
        )
        assert result is not None

    def test_plot_feature_importance(self):
        """Test feature importance plot."""
        from axiom.engine.visualization import plot_feature_importance

        importance = {"x0": 0.5, "x1": 0.3, "x2": 0.1, "x3": 0.05}
        result = plot_feature_importance(importance, top_k=4)
        assert result is not None

    def test_plot_measurements(self):
        """Test measurements scatter plot."""
        from axiom.engine.visualization import plot_measurements

        config = make_cont_config("meas_viz")
        campaign = Campaign(config)
        campaign.add_measurements([
            {"x1": 1.0, "x2": 2.0, "y": 5.0},
            {"x1": 2.0, "x2": 3.0, "y": 3.0},
        ])

        result = plot_measurements(campaign)
        assert result is not None


# ── Benchmark Tests ────────────────────────────────────────────────

class TestBenchmarks:
    def test_branin(self):
        f = Branin()
        assert f.n_dims == 2
        # Check global minimum
        for x_min in f.global_min_x:
            val = f(np.array(x_min))
            assert abs(val - f.global_min) < 1e-3

    def test_hartmann3(self):
        f = Hartmann3()
        assert f.n_dims == 3
        x_min = np.array(f.global_min_x[0])
        val = f(x_min)
        assert abs(val - f.global_min) < 1e-3

    def test_hartmann6(self):
        f = Hartmann6()
        assert f.n_dims == 6
        x_min = np.array(f.global_min_x[0])
        val = f(x_min)
        assert abs(val - f.global_min) < 1e-2

    def test_ackley(self):
        f = Ackley(n_dims=3)
        assert f.n_dims == 3
        val = f(np.zeros(3))
        assert abs(val - f.global_min) < 1e-10

    def test_rosenbrock(self):
        f = Rosenbrock(n_dims=3)
        val = f(np.ones(3))
        assert abs(val - f.global_min) < 1e-10

    def test_sphere(self):
        f = Sphere(n_dims=4)
        val = f(np.zeros(4))
        assert val == 0.0

    def test_rastrigin(self):
        f = Rastrigin(n_dims=3)
        val = f(np.zeros(3))
        assert abs(val - f.global_min) < 1e-10

    def test_six_hump_camel(self):
        f = SixHumpCamel()
        for x_min in f.global_min_x:
            val = f(np.array(x_min))
            assert abs(val - f.global_min) < 1e-3

    def test_goldstein_price(self):
        f = GoldsteinPrice()
        val = f(np.array(f.global_min_x[0]))
        assert abs(val - f.global_min) < 1e-3

    def test_beale(self):
        f = Beale()
        val = f(np.array(f.global_min_x[0]))
        assert abs(val - f.global_min) < 1e-10

    def test_list_benchmarks(self):
        names = list_benchmarks()
        assert "branin" in names
        assert "hartmann3" in names
        assert "ackley" in names
        assert len(names) >= 10

    def test_get_benchmark(self):
        f = get_benchmark("branin")
        assert f.name == "branin"
        assert f.n_dims == 2

    def test_get_benchmark_unknown(self):
        with pytest.raises(KeyError):
            get_benchmark("nonexistent")

    def test_evaluate_with_dict(self):
        f = Sphere(n_dims=2)
        val = f.evaluate({"x1": 3.0, "x2": 4.0})
        assert abs(val - 25.0) < 1e-10

    def test_benchmark_campaign(self):
        """Run a short BO campaign on Sphere (2D)."""
        result = benchmark_campaign(
            "sphere", n_iterations=5, batch_size=2,
            recommender_kind="random", seed=42, n_dims=2,
        )
        assert result["best_value"] is not None
        assert len(result["history"]) == 5
        assert result["gap"] >= 0
        assert result["benchmark"]["name"] == "sphere"


# ── Multi-Fidelity Tests ───────────────────────────────────────────

class TestMultiFidelity:
    def test_fidelity_level(self):
        fid = FidelityLevel("low", 0.3, 1.0)
        assert fid.name == "low"
        assert fid.value == 0.3
        assert fid.cost == 1.0

    def test_multi_fidelity_surrogate_fit(self):
        surrogate = MultiFidelitySurrogate()
        x = np.random.rand(20, 2)
        y = np.sum(x, axis=1)
        fidelities = np.array([0.3] * 10 + [1.0] * 10)
        surrogate.fit_with_fidelity(x, y, fidelities)
        assert surrogate.is_fitted

        mean, std = surrogate.predict(x[:5])
        assert mean.shape == (5,)
        assert std.shape == (5,)

    def test_predict_with_fidelity(self):
        surrogate = MultiFidelitySurrogate()
        x = np.random.rand(15, 2)
        y = np.sum(x, axis=1)
        fidelities = np.ones(15)
        surrogate.fit_with_fidelity(x, y, fidelities)

        mean, std = surrogate.predict_with_fidelity(x[:3], fidelity=0.5)
        # Lower fidelity should have higher uncertainty
        mean_hf, std_hf = surrogate.predict_with_fidelity(x[:3], fidelity=1.0)
        assert np.all(std >= std_hf - 1e-10)

    def test_cost_aware_acquisition(self):
        acq = CostAwareAcquisition(acquisition="ei")
        mean = np.array([1.0, 2.0, 3.0])
        std = np.array([0.5, 0.5, 0.5])
        costs = np.array([1.0, 2.0, 10.0])
        values = acq.evaluate(mean, std, best_value=0.0, costs=costs)
        # Cheaper point should have higher cost-aware acquisition
        assert values[0] >= values[2]

    def test_multi_fidelity_recommender(self):
        from axiom.models.searchspace import SearchSpaceConfig
        from axiom.models.parameters import ParameterSpec, ParamKind

        fids = [
            FidelityLevel("low", 0.3, 1.0),
            FidelityLevel("high", 1.0, 10.0),
        ]
        rec = MultiFidelityRecommender(fids, seed=42)

        ss = SearchSpaceConfig(parameters=[
            ParameterSpec(name="x1", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=[0.0, 5.0]),
            ParameterSpec(name="x2", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=[0.0, 5.0]),
        ])

        # No measurements — should use high fidelity
        recs = rec.recommend(
            batch_size=3, search_space=ss,
            measurements=[], pending=[],
        )
        assert len(recs) == 3
        assert all("fidelity" in r for r in recs)
        assert all("fidelity_name" in r for r in recs)

    def test_run_multi_fidelity_campaign(self):
        """Run a multi-fidelity campaign on a simple function."""
        def objective(x, fidelity):
            # Low fidelity is noisy, high is exact
            noise = np.random.randn() * (1 - fidelity) * 0.5
            return float(np.sum(x**2) + noise)

        fids = [
            FidelityLevel("low", 0.3, 1.0),
            FidelityLevel("high", 1.0, 10.0),
        ]

        result = run_multi_fidelity_campaign(
            objective,
            bounds=[(0.0, 5.0), (0.0, 5.0)],
            fidelity_levels=fids,
            n_iterations=5,
            batch_size=2,
            seed=42,
        )

        assert result["best_value"] is not None
        assert len(result["history"]) == 5
        assert result["total_cost"] > 0
        assert result["n_evaluations"] == 10


# ── Async Batch Tests ──────────────────────────────────────────────

class TestAsyncBatch:
    async def test_run_batch_basic(self):
        """Test basic async batch execution."""
        async def experiment(params):
            await asyncio.sleep(0.01)
            return {"y": sum(params.values())}

        runner = AsyncBatchRunner(experiment, max_concurrency=4)
        recs = [{"x1": 1.0, "x2": 2.0}, {"x1": 3.0, "x2": 4.0}, {"x1": 5.0, "x2": 6.0}]
        results = await runner.run_batch(recs)

        assert len(results) == 3
        assert all(r.is_success for r in results)
        assert results[0].targets["y"] == 3.0
        assert results[1].targets["y"] == 7.0
        assert results[2].targets["y"] == 11.0

    async def test_run_batch_concurrency(self):
        """Test that max_concurrency limits parallelism."""
        current = 0
        max_seen = 0

        async def experiment(params):
            nonlocal current, max_seen
            current += 1
            max_seen = max(max_seen, current)
            await asyncio.sleep(0.05)
            current -= 1
            return {"y": 1.0}

        runner = AsyncBatchRunner(experiment, max_concurrency=2)
        recs = [{"x": i} for i in range(6)]
        await runner.run_batch(recs)

        assert max_seen <= 2

    async def test_run_batch_timeout(self):
        """Test timeout handling."""
        async def slow_experiment(params):
            await asyncio.sleep(10)
            return {"y": 1.0}

        runner = AsyncBatchRunner(slow_experiment, timeout=0.1)
        results = await runner.run_batch([{"x": 1.0}])

        assert len(results) == 1
        assert not results[0].is_success
        assert results[0].error is not None

    async def test_run_batch_error_handling(self):
        """Test error handling in batch."""
        async def failing_experiment(params):
            if params["x"] == 2.0:
                raise ValueError("intentional failure")
            return {"y": params["x"] * 2}

        runner = AsyncBatchRunner(failing_experiment)
        recs = [{"x": 1.0}, {"x": 2.0}, {"x": 3.0}]
        results = await runner.run_batch(recs)

        assert results[0].is_success
        assert not results[1].is_success
        assert results[2].is_success

    async def test_run_and_collect_skip_errors(self):
        """Test run_and_collect with skip_errors=True."""
        async def experiment(params):
            if params["x"] >= 2.0:
                raise RuntimeError("fail")
            return {"y": params["x"]}

        runner = AsyncBatchRunner(experiment)
        measurements = await runner.run_and_collect(
            [{"x": 1.0}, {"x": 3.0}, {"x": 2.0}],
            skip_errors=True,
        )
        assert len(measurements) == 1
        assert measurements[0]["y"] == 1.0

    async def test_run_and_collect_no_skip(self):
        """Test run_and_collect with skip_errors=False raises."""
        async def experiment(params):
            raise RuntimeError("always fails")

        runner = AsyncBatchRunner(experiment)
        with pytest.raises(RuntimeError):
            await runner.run_and_collect([{"x": 1.0}], skip_errors=False)

    async def test_run_campaign_async(self):
        """Test full async campaign loop."""
        config = make_cont_config("async_test", seed=42)
        campaign = Campaign(config)

        async def experiment(params):
            await asyncio.sleep(0.001)
            return {"y": params["x1"] ** 2 + params["x2"] ** 2}

        result = await run_campaign_async(
            campaign, experiment,
            n_iterations=3, batch_size=2,
            max_concurrency=2,
        )

        assert result["n_iterations"] == 3
        # Some measurements may be deduplicated by campaign
        assert result["n_measurements"] >= 2
        assert result["best_value"] is not None

    async def test_experiment_result_to_measurement(self):
        """Test ExperimentResult conversion to measurement dict."""
        r = ExperimentResult(
            params={"x1": 1.0, "x2": 2.0},
            targets={"y": 3.0},
        )
        meas = r.to_measurement()
        assert meas["x1"] == 1.0
        assert meas["x2"] == 2.0
        assert meas["y"] == 3.0


# ── Tracking Tests ─────────────────────────────────────────────────

class TestTracking:
    def test_callback_tracker(self):
        """Test callback-based tracking."""
        events = []

        def on_event(etype, data):
            events.append((etype, data))

        tracker = CallbackTracker(on_event=on_event)
        tracker.log_campaign_start("camp1", {"name": "test"})
        tracker.log_recommendation("camp1", [{"x": 1.0}])
        tracker.log_measurement("camp1", {"x": 1.0, "y": 2.0}, iteration=0)
        tracker.log_metric("camp1", "best_value", 2.0, step=0)
        tracker.log_params("camp1", {"param": "value"})
        tracker.log_convergence("camp1", 2.0, 5)
        tracker.close()

        assert len(events) == 7
        assert events[0][0] == "campaign_start"
        assert events[1][0] == "recommendation"
        assert events[2][0] == "measurement"
        assert events[3][0] == "metric"
        assert events[4][0] == "params"
        assert events[5][0] == "convergence"
        assert events[6][0] == "close"

    def test_tracking_mixin(self):
        """Test TrackingMixin with Campaign."""
        config = make_cont_config("tracking_test")
        campaign = Campaign(config)

        events = []
        tracker = CallbackTracker(on_event=lambda etype, data: events.append(etype))

        # Add tracker
        campaign.add_tracker(tracker)
        assert len(events) == 1
        assert events[0] == "campaign_start"

        # Remove tracker
        campaign.remove_tracker(tracker)
        campaign.close_trackers()

    def test_tracker_error_handling(self):
        """Test that tracker errors don't crash the campaign."""
        class BadTracker(CallbackTracker):
            def log_measurement(self, *args, **kwargs):
                raise RuntimeError("tracker error")

        config = make_cont_config("error_test")
        campaign = Campaign(config)
        tracker = BadTracker(on_event=lambda e, d: None)
        campaign.add_tracker(tracker)

        # Should not raise
        campaign._notify_trackers("log_measurement", measurement={"x": 1.0}, iteration=0)
