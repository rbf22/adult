"""Tests for Pareto front and non-dominated set."""

import pytest
import numpy as np

from axiom.engine.pareto import (
    non_dominated_set,
    pareto_front,
    hypervolume_2d,
)


class TestNonDominatedSet:
    def test_simple(self):
        points = np.array([
            [1.0, 1.0],
            [2.0, 2.0],
            [1.5, 1.5],
        ])
        mask = non_dominated_set(points)
        assert mask[1]  # [2,2] is non-dominated
        assert not mask[0]  # [1,1] is dominated by [2,2]
        assert not mask[2]  # [1.5,1.5] is dominated by [2,2]

    def test_pareto_front(self):
        points = np.array([
            [1.0, 5.0],
            [2.0, 4.0],
            [3.0, 3.0],
            [4.0, 2.0],
            [5.0, 1.0],
            [2.0, 2.0],  # dominated
        ])
        front = pareto_front(points)
        assert len(front) == 5
        assert not np.any(np.all(front == [2.0, 2.0], axis=1))

    def test_single_point(self):
        points = np.array([[1.0, 2.0]])
        mask = non_dominated_set(points)
        assert mask[0]

    def test_all_same(self):
        points = np.array([[1.0, 1.0], [1.0, 1.0]])
        mask = non_dominated_set(points)
        # Neither dominates the other (no strict improvement)
        assert mask[0] and mask[1]


class TestHypervolume2D:
    def test_basic(self):
        points = np.array([[2.0, 2.0], [3.0, 1.0]])
        ref = np.array([0.0, 0.0])
        hv = hypervolume_2d(points, ref)
        # Sorted desc by x: [3,1], [2,2]
        # Area = (3-0)*(1-0) + (2-0)*(2-1) = 3 + 2 = 5
        assert hv == 5.0

    def test_empty(self):
        hv = hypervolume_2d(np.array([]).reshape(0, 2), np.array([0.0, 0.0]))
        assert hv == 0.0
