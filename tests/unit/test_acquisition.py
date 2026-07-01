"""Tests for acquisition functions."""

import pytest
import numpy as np

from axiom.engine.acquisition import (
    expected_improvement,
    upper_confidence_bound,
    probability_of_improvement,
    score_candidates,
    acquisition_values,
)


class TestExpectedImprovement:
    def test_basic(self):
        mean = np.array([1.0, 2.0, 3.0])
        std = np.array([0.1, 0.5, 1.0])
        best = 2.0
        ei = expected_improvement(mean, std, best)
        assert ei.shape == (3,)
        assert ei[2] > ei[0]  # higher mean + higher std = higher EI

    def test_zero_std(self):
        mean = np.array([1.0, 2.0])
        std = np.array([0.0, 0.0])
        ei = expected_improvement(mean, std, 1.5)
        assert np.all(ei == 0.0)


class TestUCB:
    def test_basic(self):
        mean = np.array([1.0, 2.0])
        std = np.array([0.1, 0.5])
        ucb = upper_confidence_bound(mean, std, 0.1)
        np.testing.assert_allclose(ucb, [1.01, 2.05])


class TestPoI:
    def test_basic(self):
        mean = np.array([1.0, 3.0])
        std = np.array([0.1, 0.1])
        poi = probability_of_improvement(mean, std, 2.0)
        assert poi[1] > poi[0]  # mean=3 > best=2, so higher PoI


class TestScoreCandidates:
    def test_returns_sorted(self):
        mean = np.array([1.0, 3.0, 2.0])
        std = np.array([0.1, 0.1, 0.1])
        indices, scores = score_candidates(mean, std, "ei", 1.5, 0.1)
        assert indices[0] == 1  # highest mean has highest EI

    def test_ucb(self):
        mean = np.array([1.0, 2.0])
        std = np.array([1.0, 0.1])
        indices, scores = score_candidates(mean, std, "ucb", 0.0, 1.0)
        # UCB = mean + 1*std => [2.0, 2.1], index 1 first
        assert indices[0] == 1


class TestAcquisitionValues:
    def test_ei(self):
        mean = np.array([1.0, 2.0])
        std = np.array([0.1, 0.5])
        vals = acquisition_values(mean, std, "ei", 1.5, 0.1)
        assert vals.shape == (2,)
