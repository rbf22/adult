"""Objective configuration models."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator

from axiom.models.targets import TargetConfig, NumericalTarget


class ObjectiveKind(str, Enum):
    """Kind of optimization objective."""

    SINGLE = "single"
    PARETO = "pareto"
    DESIRABILITY = "desirability"


class DesirabilityValue(BaseModel):
    """A desirability value for a target in a desirability objective."""

    target_name: str = Field(..., description="Name of the target")
    weight: float = Field(default=1.0, description="Weight for this target")
    mode: str = Field(default="max", description="Optimization mode: 'max', 'min', or 'match'")
    lower: float | None = Field(default=None, description="Lower bound for desirability curve")
    upper: float | None = Field(default=None, description="Upper bound for desirability curve")
    target_value: float | None = Field(default=None, description="Target for 'match' mode")


class DesirabilityObjective(BaseModel):
    """Desirability objective combining multiple targets with weights."""

    targets: list[DesirabilityValue] = Field(
        ..., description="List of desirability values for each target"
    )

    def scalarize(self, values: dict[str, float]) -> float:
        """Compute the weighted desirability score from raw target values.

        Uses Harrington's desirability function:
        d = exp(-exp(-(y - y_low) / (y_high - y_low))) for maximization
        d = exp(-exp((y - y_high) / (y_high - y_low))) for minimization
        d = exp(-|y - target| / scale) for match

        Then combines: D = (prod d_i^w_i)^(1/sum w_i)

        Args:
            values: Dict mapping target names to raw measured values.

        Returns:
            Scalar desirability score in [0, 1].
        """
        import math

        total_weight = 0.0
        log_sum = 0.0

        for dv in self.targets:
            raw = values.get(dv.target_name)
            if raw is None:
                continue

            if dv.mode == "max":
                lo = dv.lower if dv.lower is not None else 0.0
                hi = dv.upper if dv.upper is not None else 1.0
                scale = hi - lo
                if scale < 1e-10:
                    d = 0.5
                else:
                    d = math.exp(-math.exp(-(raw - lo) / scale))
            elif dv.mode == "min":
                lo = dv.lower if dv.lower is not None else 0.0
                hi = dv.upper if dv.upper is not None else 1.0
                scale = hi - lo
                if scale < 1e-10:
                    d = 0.5
                else:
                    d = math.exp(-math.exp((raw - hi) / scale))
            else:  # match
                if dv.target_value is None:
                    d = 0.5
                else:
                    scale = ((dv.upper or 1.0) - (dv.lower or 0.0))
                    if scale < 1e-10:
                        scale = 1.0
                    d = math.exp(-abs(raw - dv.target_value) / scale)

            d = max(d, 1e-10)  # avoid log(0)
            log_sum += dv.weight * math.log(d)
            total_weight += dv.weight

        if total_weight < 1e-10:
            return 0.0

        return math.exp(log_sum / total_weight)


class ObjectiveConfig(BaseModel):
    """Configuration for the optimization objective.

    Supports single-target optimization, multi-objective (Pareto),
    and desirability-based objectives.
    """

    kind: ObjectiveKind = Field(default=ObjectiveKind.SINGLE, description="Objective type")
    target: TargetConfig | None = Field(
        default=None, description="Target for single-objective optimization"
    )
    targets: list[TargetConfig] | None = Field(
        default=None, description="Targets for Pareto multi-objective optimization"
    )
    desirability: DesirabilityObjective | None = Field(
        default=None, description="Desirability configuration for desirability objectives"
    )

    @field_validator("target", mode="before")
    @classmethod
    def _convert_target(cls, v):
        if isinstance(v, NumericalTarget):
            return TargetConfig(
                name=v.name, mode=v.mode, bounds=v.bounds, target_value=v.target_value
            )
        return v

    @field_validator("targets", mode="before")
    @classmethod
    def _convert_targets(cls, v):
        if v is None:
            return v
        result = []
        for t in v:
            if isinstance(t, NumericalTarget):
                result.append(TargetConfig(
                    name=t.name, mode=t.mode, bounds=t.bounds, target_value=t.target_value
                ))
            else:
                result.append(t)
        return result

    def get_targets(self) -> list[NumericalTarget]:
        """Get all targets as NumericalTarget objects."""
        if self.kind == ObjectiveKind.SINGLE:
            if self.target is None:
                raise ValueError("Single objective requires 'target'")
            return [self.target.to_numerical()]
        elif self.kind == ObjectiveKind.PARETO:
            if self.targets is None:
                raise ValueError("Pareto objective requires 'targets'")
            return [t.to_numerical() for t in self.targets]
        elif self.kind == ObjectiveKind.DESIRABILITY:
            if self.desirability is None:
                raise ValueError("Desirability objective requires 'desirability'")
            return [
                NumericalTarget(
                    name=dv.target_name,
                    mode=dv.mode,  # type: ignore
                    bounds=(dv.lower, dv.upper) if dv.lower is not None and dv.upper is not None else None,
                    target_value=dv.target_value,
                )
                for dv in self.desirability.targets
            ]
        raise ValueError(f"Unknown objective kind: {self.kind}")

    def scalarize(self, values: dict[str, float]) -> float:
        """Compute a scalar objective value from raw target measurements.

        For single-target: applies the target's transform.
        For desirability: applies Harrington desirability scalarization.
        For Pareto: not applicable (use get_targets + non_dominated_set).

        Args:
            values: Dict mapping target names to raw measured values.

        Returns:
            Scalar objective value (higher is better).
        """
        if self.kind == ObjectiveKind.SINGLE:
            targets = self.get_targets()
            return targets[0].transform(values[targets[0].name])
        elif self.kind == ObjectiveKind.DESIRABILITY:
            if self.desirability is None:
                raise ValueError("Desirability objective requires 'desirability'")
            return self.desirability.scalarize(values)
        else:
            raise ValueError(f"scalarize not supported for {self.kind}")
