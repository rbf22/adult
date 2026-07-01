"""Constraint specification models."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ConstraintKind(str, Enum):
    """Kind of constraint."""

    EXCLUDE = "exclude"
    INCLUDE = "include"
    SUM = "sum"
    PRODUCT = "product"
    NO_DUPLICATES = "no_duplicates"
    CARDINALITY = "cardinality"


class ConstraintOperator(str, Enum):
    """Comparison operators for constraints."""

    EQ = "=="
    NE = "!="
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="


class ConstraintSpec(BaseModel):
    """Specification for a constraint on the search space.

    Constraints filter the candidate set by evaluating boolean expressions
    over parameter values. Supported kinds:

    - **exclude**: Exclude combinations where parameters match given values
    - **include**: Only include combinations where parameters match given values
    - **sum**: Constrain the sum of specified parameters
    - **product**: Constrain the product of specified parameters
    - **no_duplicates**: Require all specified parameters to have distinct values
    - **cardinality**: Limit the number of non-zero/active parameters
    """

    kind: ConstraintKind = Field(..., description="Constraint type")
    parameters: list[str] = Field(..., description="Parameter names involved in the constraint")
    operator: ConstraintOperator | None = Field(
        default=None, description="Comparison operator (for sum/product constraints)"
    )
    threshold: float | None = Field(
        default=None, description="Threshold value for comparison"
    )
    values: dict[str, list] | None = Field(
        default=None,
        description="Parameter→values mapping for exclude/include constraints",
    )

    def evaluate(self, candidate: dict[str, float | int | str]) -> bool:
        """Evaluate whether a candidate satisfies this constraint.

        Returns True if the candidate is valid (passes the constraint).
        """
        if self.kind == ConstraintKind.EXCLUDE:
            if self.values is None:
                return True
            for param, excluded_vals in self.values.items():
                if param in candidate and candidate[param] in excluded_vals:
                    return False
            return True

        elif self.kind == ConstraintKind.INCLUDE:
            if self.values is None:
                return True
            for param, included_vals in self.values.items():
                if param in candidate and candidate[param] not in included_vals:
                    return False
            return True

        elif self.kind == ConstraintKind.SUM:
            if self.operator is None or self.threshold is None:
                return True
            total = sum(candidate[p] for p in self.parameters if p in candidate)
            return self._compare(total)

        elif self.kind == ConstraintKind.PRODUCT:
            if self.operator is None or self.threshold is None:
                return True
            product = 1.0
            for p in self.parameters:
                if p in candidate:
                    product *= candidate[p]
            return self._compare(product)

        elif self.kind == ConstraintKind.NO_DUPLICATES:
            vals = [candidate[p] for p in self.parameters if p in candidate]
            return len(vals) == len(set(vals))

        elif self.kind == ConstraintKind.CARDINALITY:
            if self.operator is None or self.threshold is None:
                return True
            active = sum(
                1 for p in self.parameters
                if p in candidate and candidate[p] != 0 and candidate[p] != ""
            )
            return self._compare(float(active))

        return True

    def _compare(self, value: float) -> bool:
        if self.operator is None or self.threshold is None:
            return True
        if self.operator == ConstraintOperator.EQ:
            return value == self.threshold
        elif self.operator == ConstraintOperator.NE:
            return value != self.threshold
        elif self.operator == ConstraintOperator.LT:
            return value < self.threshold
        elif self.operator == ConstraintOperator.LE:
            return value <= self.threshold
        elif self.operator == ConstraintOperator.GT:
            return value > self.threshold
        elif self.operator == ConstraintOperator.GE:
            return value >= self.threshold
        return True
