"""Tests for additional constraint types."""

import pytest

from axiom.models.constraints import (
    ConstraintSpec,
    ConstraintKind,
    ConstraintOperator,
)


class TestNoDuplicatesConstraint:
    def test_all_distinct(self):
        constraint = ConstraintSpec(
            kind=ConstraintKind.NO_DUPLICATES,
            parameters=["a", "b", "c"],
        )
        candidate = {"a": "x", "b": "y", "c": "z"}
        assert constraint.evaluate(candidate)

    def test_has_duplicates(self):
        constraint = ConstraintSpec(
            kind=ConstraintKind.NO_DUPLICATES,
            parameters=["a", "b", "c"],
        )
        candidate = {"a": "x", "b": "x", "c": "z"}
        assert not constraint.evaluate(candidate)


class TestCardinalityConstraint:
    def test_within_limit(self):
        constraint = ConstraintSpec(
            kind=ConstraintKind.CARDINALITY,
            parameters=["a", "b", "c"],
            operator=ConstraintOperator.LE,
            threshold=2,
        )
        candidate = {"a": 1, "b": 0, "c": 2}
        assert constraint.evaluate(candidate)  # 2 active <= 2

    def test_exceeds_limit(self):
        constraint = ConstraintSpec(
            kind=ConstraintKind.CARDINALITY,
            parameters=["a", "b", "c"],
            operator=ConstraintOperator.LE,
            threshold=1,
        )
        candidate = {"a": 1, "b": 2, "c": 0}
        assert not constraint.evaluate(candidate)  # 2 active > 1

    def test_exact_cardinality(self):
        constraint = ConstraintSpec(
            kind=ConstraintKind.CARDINALITY,
            parameters=["a", "b", "c"],
            operator=ConstraintOperator.EQ,
            threshold=2,
        )
        candidate = {"a": 1, "b": 0, "c": 3}
        assert constraint.evaluate(candidate)


class TestProductConstraint:
    def test_product_le(self):
        constraint = ConstraintSpec(
            kind=ConstraintKind.PRODUCT,
            parameters=["a", "b"],
            operator=ConstraintOperator.LE,
            threshold=10.0,
        )
        assert constraint.evaluate({"a": 2.0, "b": 3.0})  # 6 <= 10
        assert not constraint.evaluate({"a": 3.0, "b": 4.0})  # 12 > 10
