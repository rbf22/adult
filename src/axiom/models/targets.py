"""Target models for optimization objectives."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class TargetMode(str, Enum):
    """Optimization mode for a target."""

    MAX = "max"
    MIN = "min"
    MATCH = "match"


class NumericalTarget(BaseModel):
    """A numerical target to optimize."""

    name: str = Field(..., description="Target variable name")
    mode: TargetMode = Field(default=TargetMode.MAX, description="Optimization mode")
    bounds: tuple[float, float] | None = Field(
        default=None, description="Known bounds for the target (used in normalization)"
    )
    target_value: float | None = Field(
        default=None,
        description="Target value for 'match' mode",
    )

    def transform(self, value: float) -> float:
        """Transform a raw measurement to internal optimization space (always maximize)."""
        if self.mode == TargetMode.MAX:
            return value
        elif self.mode == TargetMode.MIN:
            return -value
        else:  # MATCH
            if self.target_value is None:
                raise ValueError(f"Target '{self.name}' in match mode requires target_value")
            return -abs(value - self.target_value)

    def inverse_transform(self, value: float) -> float:
        """Reverse the transform."""
        if self.mode == TargetMode.MAX:
            return value
        elif self.mode == TargetMode.MIN:
            return -value
        else:  # MATCH — not invertible
            raise ValueError("Match mode is not invertible")


class BinaryTarget(BaseModel):
    """A binary (success/failure) target."""

    name: str = Field(..., description="Target variable name")
    mode: TargetMode = Field(default=TargetMode.MAX, description="Optimization mode")
    success_value: float = Field(default=1.0, description="Value representing success")
    failure_value: float = Field(default=0.0, description="Value representing failure")

    def transform(self, value: float) -> float:
        if self.mode == TargetMode.MAX:
            return value
        return -value


class TargetConfig(BaseModel):
    """Configuration for a target — wraps numerical or binary targets."""

    kind: str = Field(default="numerical", description="'numerical' or 'binary'")
    name: str = Field(..., description="Target variable name")
    mode: TargetMode = Field(default=TargetMode.MAX)
    bounds: tuple[float, float] | None = None
    target_value: float | None = None

    def to_numerical(self) -> NumericalTarget:
        return NumericalTarget(
            name=self.name, mode=self.mode, bounds=self.bounds, target_value=self.target_value
        )
