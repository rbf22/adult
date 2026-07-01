"""Tests for recommender protocol and implementations."""

import pytest
import numpy as np

from axiom.engine.recommender import (
    RecommenderProtocol,
    RandomRecommender,
    FPSRecommender,
    BayesianRecommender,
    TwoPhaseMetaRecommender,
    SequentialMetaRecommender,
    create_recommender,
    _enumerate_candidates,
    _candidates_to_matrix,
)
from axiom.models.parameters import ParameterSpec, ParamKind
from axiom.models.searchspace import SearchSpaceConfig
from axiom.models.recommenders import RecommenderConfig, RecommenderKind


def make_search_space():
    return SearchSpaceConfig(parameters=[
        ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
        ParameterSpec(name="b", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2, 3]),
    ])


class TestEnumerateCandidates:
    def test_discrete_enumeration(self):
        ss = make_search_space()
        candidates = _enumerate_candidates(ss)
        assert len(candidates) == 9  # 3 * 3
        assert all("a" in c and "b" in c for c in candidates)

    def test_continuous_midpoint(self):
        ss = SearchSpaceConfig(parameters=[
            ParameterSpec(name="x", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=(0.0, 10.0)),
            ParameterSpec(name="y", kind=ParamKind.CATEGORICAL, values=["a", "b"]),
        ])
        candidates = _enumerate_candidates(ss)
        assert len(candidates) == 2
        assert all(c["x"] == 5.0 for c in candidates)

    def test_empty_space(self):
        ss = SearchSpaceConfig(parameters=[])
        candidates = _enumerate_candidates(ss)
        assert candidates == [{}]


class TestRandomRecommender:
    def test_basic_recommend(self):
        ss = make_search_space()
        rec = RandomRecommender(seed=42)
        result = rec.recommend(batch_size=3, search_space=ss, measurements=[], pending=[])
        assert len(result) == 3
        assert all("a" in c and "b" in c for c in result)

    def test_batch_larger_than_candidates(self):
        ss = make_search_space()
        rec = RandomRecommender(seed=42)
        result = rec.recommend(batch_size=20, search_space=ss, measurements=[], pending=[])
        assert len(result) <= 9

    def test_reproducible(self):
        ss = make_search_space()
        rec1 = RandomRecommender(seed=42)
        rec2 = RandomRecommender(seed=42)
        r1 = rec1.recommend(3, ss, [], [])
        r2 = rec2.recommend(3, ss, [], [])
        assert r1 == r2


class TestFPSRecommender:
    def test_basic_recommend(self):
        ss = make_search_space()
        rec = FPSRecommender(seed=42)
        result = rec.recommend(batch_size=3, search_space=ss, measurements=[], pending=[])
        assert len(result) == 3

    def test_small_space(self):
        ss = SearchSpaceConfig(parameters=[
            ParameterSpec(name="x", kind=ParamKind.CATEGORICAL, values=["a", "b"]),
        ])
        rec = FPSRecommender(seed=42)
        result = rec.recommend(batch_size=5, search_space=ss, measurements=[], pending=[])
        assert len(result) == 2


class TestTwoPhaseMetaRecommender:
    def test_uses_initial_then_main(self):
        ss = make_search_space()
        rec = TwoPhaseMetaRecommender(
            initial_recommender=RandomRecommender(seed=42),
            recommender=RandomRecommender(seed=99),
            switch_after=1,
        )
        # First batch: initial
        r1 = rec.recommend(3, ss, [], [])
        assert len(r1) == 3
        # After 3 measurements (1 batch of 3): main
        from axiom.models.campaign import Measurement
        measurements = [
            Measurement(params={"a": "x", "b": 1}, targets={"y": 1.0}),
            Measurement(params={"a": "y", "b": 2}, targets={"y": 2.0}),
            Measurement(params={"a": "z", "b": 3}, targets={"y": 3.0}),
        ]
        r2 = rec.recommend(3, ss, measurements, [])
        assert len(r2) == 3


class TestSequentialMetaRecommender:
    def test_cycles_through(self):
        ss = make_search_space()
        rec = SequentialMetaRecommender(
            recommenders=[RandomRecommender(seed=1), RandomRecommender(seed=2)],
            mode="reuse_last",
        )
        r1 = rec.recommend(2, ss, [], [])
        r2 = rec.recommend(2, ss, [], [])
        r3 = rec.recommend(2, ss, [], [])
        assert len(r1) == 2
        assert len(r2) == 2
        assert len(r3) == 2  # reuses last

    def test_cycle_mode(self):
        ss = make_search_space()
        rec = SequentialMetaRecommender(
            recommenders=[RandomRecommender(seed=1), RandomRecommender(seed=2)],
            mode="cycle",
        )
        rec.recommend(2, ss, [], [])
        rec.recommend(2, ss, [], [])
        rec.recommend(2, ss, [], [])  # should cycle back
        assert rec._index == 1  # wrapped around


class TestCreateRecommender:
    def test_random(self):
        config = RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42)
        rec = create_recommender(config)
        assert isinstance(rec, RandomRecommender)

    def test_fps(self):
        config = RecommenderConfig(kind=RecommenderKind.FPS)
        rec = create_recommender(config)
        assert isinstance(rec, FPSRecommender)

    def test_bayesian(self):
        config = RecommenderConfig(kind=RecommenderKind.BAYESIAN, acquisition="ei")
        rec = create_recommender(config)
        assert isinstance(rec, BayesianRecommender)

    def test_two_phase(self):
        config = RecommenderConfig(kind=RecommenderKind.TWO_PHASE, n_initial=3)
        rec = create_recommender(config)
        assert isinstance(rec, TwoPhaseMetaRecommender)
