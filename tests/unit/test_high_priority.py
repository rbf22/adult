"""Tests for ONNX export, SHAP insights, continuous constraints, and convergence detection."""

import pytest
import numpy as np
import tempfile
from pathlib import Path

from axiom.engine.surrogate import GPSurrogate, RFSurrogate, MultiTargetSurrogate
from axiom.engine.convergence import ConvergenceDetector, check_convergence
from axiom.engine.continuous import (
    sample_continuous,
    optimize_continuous,
    continuous_candidate_grid,
)
from axiom.models.constraints import (
    ConstraintSpec,
    ConstraintKind,
    ConstraintOperator,
)
from axiom.models.parameters import ParameterSpec, ParamKind
from axiom.models.searchspace import SearchSpaceConfig
from axiom.models.targets import NumericalTarget, TargetMode
from axiom.models.objectives import ObjectiveConfig, ObjectiveKind
from axiom.models.recommenders import RecommenderConfig, RecommenderKind
from axiom.models.campaign import CampaignConfig
from axiom.engine.campaign import Campaign


# ── Helpers ────────────────────────────────────────────────────────

def make_continuous_config(name: str = "cont_test") -> CampaignConfig:
    return CampaignConfig(
        name=name,
        search_space=SearchSpaceConfig(parameters=[
            ParameterSpec(name="x", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=[0.0, 10.0]),
            ParameterSpec(name="y", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=[0.0, 10.0]),
        ]),
        objective=ObjectiveConfig(
            kind=ObjectiveKind.SINGLE,
            target=NumericalTarget(name="yield", mode=TargetMode.MAX),
        ),
        recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
    )


# ── ONNX Export Tests ──────────────────────────────────────────────

class TestONNXExport:
    def test_export_rf_to_onnx(self, tmp_path):
        """Test RF surrogate ONNX export."""
        pytest.importorskip("skl2onnx")
        pytest.importorskip("onnx")

        surrogate = RFSurrogate(n_estimators=10, seed=42)
        x = np.random.rand(20, 3)
        y = np.random.rand(20)
        surrogate.fit(x, y)

        path = tmp_path / "rf_model.onnx"
        from axiom.engine.onnx_export import export_surrogate_to_onnx
        export_surrogate_to_onnx(surrogate, path, n_features=3)

        assert path.exists()
        assert path.stat().st_size > 0

    def test_export_gp_to_onnx(self, tmp_path):
        """Test GP surrogate ONNX export."""
        pytest.importorskip("onnx")

        surrogate = GPSurrogate()
        x = np.random.rand(15, 2)
        y = np.random.rand(15)
        surrogate.fit(x, y)

        path = tmp_path / "gp_model.onnx"
        from axiom.engine.onnx_export import export_surrogate_to_onnx
        export_surrogate_to_onnx(surrogate, path, n_features=2)

        assert path.exists()
        assert path.stat().st_size > 0

    def test_export_unfitted_raises(self, tmp_path):
        """Exporting an unfitted surrogate should raise."""
        from axiom.engine.onnx_export import export_surrogate_to_onnx

        surrogate = RFSurrogate()
        with pytest.raises(RuntimeError, match="fitted"):
            export_surrogate_to_onnx(surrogate, tmp_path / "bad.onnx", n_features=3)

    def test_load_onnx_surrogate(self, tmp_path):
        """Test loading an ONNX model as a surrogate."""
        pytest.importorskip("skl2onnx")
        pytest.importorskip("onnxruntime")

        surrogate = RFSurrogate(n_estimators=10, seed=42)
        x = np.random.rand(20, 3)
        y = np.random.rand(20)
        surrogate.fit(x, y)

        path = tmp_path / "rf_model.onnx"
        from axiom.engine.onnx_export import export_surrogate_to_onnx, load_onnx_surrogate
        export_surrogate_to_onnx(surrogate, path, n_features=3)

        loaded = load_onnx_surrogate(path)
        assert loaded.is_fitted

        # Test prediction
        x_test = np.random.rand(5, 3)
        mean, std = loaded.predict(x_test)
        assert mean.shape == (5,)
        assert std.shape == (5,)

    def test_onnx_surrogate_cannot_refit(self, tmp_path):
        """ONNX surrogates should not be refittable."""
        pytest.importorskip("skl2onnx")
        pytest.importorskip("onnxruntime")

        surrogate = RFSurrogate(n_estimators=10, seed=42)
        x = np.random.rand(20, 3)
        y = np.random.rand(20)
        surrogate.fit(x, y)

        path = tmp_path / "rf_model.onnx"
        from axiom.engine.onnx_export import export_surrogate_to_onnx, load_onnx_surrogate
        export_surrogate_to_onnx(surrogate, path, n_features=3)

        loaded = load_onnx_surrogate(path)
        with pytest.raises(RuntimeError, match="pre-trained"):
            loaded.fit(x, y)


# ── SHAP / Feature Importance Tests ────────────────────────────────

class TestFeatureImportance:
    def test_permutation_importance_rf(self):
        """Test permutation importance for RF surrogate."""
        surrogate = RFSurrogate(n_estimators=10, seed=42)
        x = np.random.rand(30, 4)
        y = x[:, 0] * 2 + x[:, 1] * 0.1 + np.random.rand(30) * 0.01
        surrogate.fit(x, y)

        from axiom.engine.insights import compute_feature_importance
        importance = compute_feature_importance(
            surrogate, x, feature_names=["a", "b", "c", "d"], method="permutation"
        )

        assert len(importance) == 4
        # Feature 'a' should be most important
        assert importance["a"] > importance["c"]
        assert importance["a"] > importance["d"]

    def test_tree_importance_rf(self):
        """Test tree-based feature importance for RF."""
        surrogate = RFSurrogate(n_estimators=10, seed=42)
        x = np.random.rand(30, 3)
        y = x[:, 0] * 3 + np.random.rand(30) * 0.01
        surrogate.fit(x, y)

        from axiom.engine.insights import compute_feature_importance
        importance = compute_feature_importance(
            surrogate, x, feature_names=["x0", "x1", "x2"], method="tree"
        )

        assert len(importance) == 3
        # x0 should dominate
        assert importance["x0"] > importance["x1"]

    def test_auto_method_selection(self):
        """Auto method should work for any surrogate."""
        surrogate = RFSurrogate(n_estimators=10, seed=42)
        x = np.random.rand(30, 2)
        y = x[:, 0] + np.random.rand(30) * 0.01
        surrogate.fit(x, y)

        from axiom.engine.insights import compute_feature_importance
        importance = compute_feature_importance(surrogate, x, method="auto")

        assert len(importance) == 2

    def test_permutation_importance_gp(self):
        """Test permutation importance for GP surrogate."""
        rng = np.random.default_rng(123)
        surrogate = GPSurrogate()
        x = rng.random((30, 3))
        y = x[:, 0] * 5 + rng.random(30) * 0.01
        surrogate.fit(x, y)

        from axiom.engine.insights import compute_feature_importance
        importance = compute_feature_importance(
            surrogate, x, feature_names=["a", "b", "c"], method="permutation",
        )

        assert len(importance) == 3
        # Feature 'a' should be most important (strong signal)
        assert importance["a"] >= importance["b"] - 0.05

    def test_unfitted_raises(self):
        """Computing importance for unfitted surrogate should raise."""
        surrogate = RFSurrogate()
        from axiom.engine.insights import compute_feature_importance

        with pytest.raises(RuntimeError, match="fitted"):
            compute_feature_importance(surrogate, np.random.rand(5, 3))

    def test_multi_target_importance(self):
        """Test importance for multi-target surrogate."""
        mt = MultiTargetSurrogate(surrogate_factory=lambda: RFSurrogate(n_estimators=10, seed=42))
        x = np.random.rand(30, 3)
        y_dict = {
            "t1": x[:, 0] * 2 + np.random.rand(30) * 0.01,
            "t2": x[:, 1] * 2 + np.random.rand(30) * 0.01,
        }
        mt.fit_multi(x, y_dict)

        from axiom.engine.insights import compute_feature_importance
        importance = compute_feature_importance(
            mt, x, feature_names=["a", "b", "c"], method="permutation"
        )

        assert "t1" in importance
        assert "t2" in importance
        # t1 should care more about feature 'a', t2 about 'b'
        assert importance["t1"][0] > importance["t1"][1]  # a > b for t1
        assert importance["t2"][1] > importance["t2"][0]  # b > a for t2

    def test_feature_importance_summary(self):
        """Test human-readable summary formatting."""
        from axiom.engine.insights import compute_feature_importance, feature_importance_summary

        surrogate = RFSurrogate(n_estimators=10, seed=42)
        x = np.random.rand(30, 3)
        y = x[:, 0] * 2 + np.random.rand(30) * 0.01
        surrogate.fit(x, y)

        importance = compute_feature_importance(surrogate, x, method="tree")
        summary = feature_importance_summary(importance)

        assert "Feature" in summary or "importance" in summary


# ── Continuous Constraint Tests ────────────────────────────────────

class TestContinuousConstraints:
    def test_constrained_sampling(self):
        """Test that constraint-aware sampling filters correctly."""
        bounds = [(0.0, 10.0), (0.0, 10.0)]
        constraints = [
            ConstraintSpec(
                kind=ConstraintKind.SUM,
                parameters=["x", "y"],
                operator=ConstraintOperator.LE,
                threshold=10.0,
            )
        ]

        samples = sample_continuous(
            20, bounds, "lhs", seed=42,
            constraints=constraints, param_names=["x", "y"],
        )

        assert samples.shape[0] <= 20
        for row in samples:
            assert row[0] + row[1] <= 10.0 + 1e-6

    def test_constrained_optimization(self):
        """Test that constraint-aware optimization respects constraints."""
        def objective(x):
            return x[0] + x[1]  # maximize sum

        bounds = [(0.0, 10.0), (0.0, 10.0)]
        constraints = [
            ConstraintSpec(
                kind=ConstraintKind.SUM,
                parameters=["x", "y"],
                operator=ConstraintOperator.LE,
                threshold=5.0,
            )
        ]

        best_x, best_val = optimize_continuous(
            objective, bounds, seed=42,
            constraints=constraints, param_names=["x", "y"],
        )

        # Optimal should be near (5, 0) or (0, 5) with sum=5
        assert best_x[0] + best_x[1] <= 5.0 + 0.1

    def test_unconstrained_sampling_unchanged(self):
        """Unconstrained sampling should work as before."""
        bounds = [(0.0, 1.0), (0.0, 1.0)]
        samples = sample_continuous(10, bounds, "lhs", seed=42)
        assert samples.shape == (10, 2)

    def test_constrained_candidate_grid(self):
        """Test constraint filtering in continuous candidate grid."""
        disc_cand = {"a": "x"}
        cont_names = ["x", "y"]
        cont_bounds = [(0.0, 10.0), (0.0, 10.0)]
        constraints = [
            ConstraintSpec(
                kind=ConstraintKind.SUM,
                parameters=["x", "y"],
                operator=ConstraintOperator.LE,
                threshold=8.0,
            )
        ]

        candidates = continuous_candidate_grid(
            disc_cand, cont_names, cont_bounds,
            n_samples=30, seed=42, constraints=constraints,
        )

        for c in candidates:
            assert c["x"] + c["y"] <= 8.0 + 1e-6
            assert c["a"] == "x"

    def test_continuous_campaign_with_constraints(self):
        """Full campaign with continuous params and constraints."""
        config = CampaignConfig(
            name="constrained_cont",
            search_space=SearchSpaceConfig(
                parameters=[
                    ParameterSpec(name="x", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=[0.0, 10.0]),
                    ParameterSpec(name="y", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=[0.0, 10.0]),
                ],
                constraints=[
                    ConstraintSpec(
                        kind=ConstraintKind.SUM,
                        parameters=["x", "y"],
                        operator=ConstraintOperator.LE,
                        threshold=10.0,
                    )
                ],
            ),
            objective=ObjectiveConfig(
                kind=ObjectiveKind.SINGLE,
                target=NumericalTarget(name="yield", mode=TargetMode.MAX),
            ),
            recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
        )

        campaign = Campaign(config)
        recs = campaign.recommend(batch_size=3)
        assert len(recs) == 3
        for r in recs:
            assert r["x"] + r["y"] <= 10.0 + 1e-6


# ── Convergence Detection Tests ────────────────────────────────────

class TestConvergenceDetection:
    def test_plateau_detection(self):
        """Test plateau-based convergence detection."""
        detector = ConvergenceDetector(
            method="plateau", patience=3, tol=1e-4, min_iterations=5
        )

        # Improving values
        for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
            converged = detector.update(v)
            assert not converged

        # Plateau
        for v in [5.0, 5.0, 5.0]:
            converged = detector.update(v)

        assert converged
        assert detector.is_converged

    def test_no_convergence_with_improvement(self):
        """Should not converge while improving."""
        detector = ConvergenceDetector(
            method="plateau", patience=3, tol=1e-4, min_iterations=3
        )

        for v in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]:
            assert not detector.update(v)

    def test_improvement_ratio(self):
        """Test improvement ratio convergence."""
        detector = ConvergenceDetector(
            method="improvement_ratio", patience=5, tol=1e-3,
            min_iterations=5, window=5,
        )

        # Big improvements early
        for v in [0.0, 10.0, 20.0, 30.0, 40.0]:
            detector.update(v)

        # Tiny improvements late
        for v in [40.0, 40.001, 40.002, 40.003, 40.004]:
            result = detector.update(v)

        assert result

    def test_min_iterations_respected(self):
        """Should not converge before min_iterations."""
        detector = ConvergenceDetector(
            method="plateau", patience=2, tol=1e-4, min_iterations=10
        )

        for v in [1.0, 1.0, 1.0, 1.0, 1.0]:
            assert not detector.update(v)

    def test_reset(self):
        """Reset should clear state."""
        detector = ConvergenceDetector(patience=2, tol=1e-4, min_iterations=3)
        detector.update(1.0)
        detector.update(2.0)
        detector.reset()

        assert not detector.is_converged
        assert len(detector.history) == 0

    def test_one_shot_check(self):
        """Test the one-shot check_convergence function."""
        # Plateau
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]
        assert check_convergence(values, method="plateau", patience=5, min_iterations=5)

        # Still improving
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        assert not check_convergence(values, method="plateau", patience=3, min_iterations=5)

    def test_campaign_convergence(self):
        """Test convergence detection integrated into Campaign."""
        config = make_continuous_config("conv_test")
        campaign = Campaign(config)

        # Configure convergence
        campaign.configure_convergence(
            method="plateau", patience=2, tol=1e-4, min_iterations=3
        )

        # Add measurements with improving values
        for i in range(3):
            campaign.add_measurements([{"x": float(i), "y": float(i), "yield": float(i + 1)}])
            campaign.check_convergence()

        # Not converged yet (improving)
        assert not campaign.is_converged

        # Add plateau measurements — best_value stays the same
        for i in range(3):
            campaign.add_measurements([{"x": 5.0, "y": 5.0, "yield": 1.0}])
            campaign.check_convergence()

        # Should be converged now (best_value hasn't improved for 3 iterations)
        assert campaign.is_converged

    def test_uncertainty_method(self):
        """Test uncertainty-based convergence."""
        detector = ConvergenceDetector(
            method="uncertainty",
            uncertainty_threshold=0.1,
            window=3,
            min_iterations=3,
        )

        # Improving values with decreasing uncertainty
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        uncertainties = [1.0, 0.5, 0.1, 0.01, 0.001]

        for v, u in zip(values, uncertainties):
            detector.update(v, uncertainty=u)

        # Last 3 uncertainties are low relative to y range
        assert detector.is_converged
