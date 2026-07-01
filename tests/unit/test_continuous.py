"""Tests for continuous space sampling and optimization."""

import pytest
import numpy as np

from axiom.engine.continuous import (
    latin_hypercube,
    sobol_samples,
    random_samples,
    sample_continuous,
    optimize_continuous,
    continuous_candidate_grid,
)


class TestLatinHypercube:
    def test_shape(self):
        bounds = [(0.0, 1.0), (10.0, 20.0)]
        samples = latin_hypercube(20, 2, bounds, seed=42)
        assert samples.shape == (20, 2)

    def test_within_bounds(self):
        bounds = [(0.0, 1.0), (10.0, 20.0)]
        samples = latin_hypercube(20, 2, bounds, seed=42)
        assert np.all(samples[:, 0] >= 0.0) and np.all(samples[:, 0] <= 1.0)
        assert np.all(samples[:, 1] >= 10.0) and np.all(samples[:, 1] <= 20.0)

    def test_coverage(self):
        bounds = [(0.0, 1.0)]
        samples = latin_hypercube(50, 1, bounds, seed=42)
        # LHS should have good coverage — check that all 5 bins have at least one sample
        hist, _ = np.histogram(samples[:, 0], bins=5)
        assert np.all(hist > 0)


class TestSobolSamples:
    def test_shape(self):
        bounds = [(0.0, 1.0), (10.0, 20.0)]
        samples = sobol_samples(16, bounds, seed=42)
        assert samples.shape == (16, 2)

    def test_within_bounds(self):
        bounds = [(-5.0, 5.0)]
        samples = sobol_samples(8, bounds, seed=42)
        assert np.all(samples[:, 0] >= -5.0) and np.all(samples[:, 0] <= 5.0)


class TestSampleContinuous:
    def test_lhs(self):
        bounds = [(0.0, 1.0), (10.0, 20.0)]
        samples = sample_continuous(10, bounds, "lhs", seed=42)
        assert samples.shape == (10, 2)

    def test_sobol(self):
        bounds = [(0.0, 1.0)]
        samples = sample_continuous(8, bounds, "sobol", seed=42)
        assert samples.shape == (8, 1)

    def test_random(self):
        bounds = [(0.0, 1.0)]
        samples = sample_continuous(5, bounds, "random", seed=42)
        assert samples.shape == (5, 1)


class TestOptimizeContinuous:
    def test_simple_quadratic(self):
        # Maximize f(x) = -(x-3)^2 + 10, max at x=3
        def objective(x):
            return -((x[0] - 3) ** 2) + 10

        best_x, best_val = optimize_continuous(objective, [(0.0, 5.0)], seed=42)
        assert abs(best_x[0] - 3.0) < 0.5
        assert abs(best_val - 10.0) < 0.5

    def test_2d(self):
        # Maximize f(x,y) = -(x-1)^2 - (y-2)^2
        def objective(x):
            return -((x[0] - 1) ** 2) - (x[1] - 2) ** 2

        best_x, best_val = optimize_continuous(objective, [(0.0, 3.0), (0.0, 3.0)], seed=42)
        assert abs(best_x[0] - 1.0) < 0.5
        assert abs(best_x[1] - 2.0) < 0.5


class TestContinuousCandidateGrid:
    def test_generates_candidates(self):
        disc = {"a": "x", "b": 1}
        cont_names = ["t", "pH"]
        cont_bounds = [(30.0, 60.0), (5.0, 8.0)]
        candidates = continuous_candidate_grid(
            disc, cont_names, cont_bounds, n_samples=10, seed=42
        )
        assert len(candidates) == 10
        assert all(c["a"] == "x" and c["b"] == 1 for c in candidates)
        assert all(30.0 <= c["t"] <= 60.0 for c in candidates)
        assert all(5.0 <= c["pH"] <= 8.0 for c in candidates)
