"""Parameter specification models."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class ParamKind(str, Enum):
    """Kind of parameter in the search space."""

    NUMERICAL_CONTINUOUS = "numerical_continuous"
    NUMERICAL_DISCRETE = "numerical_discrete"
    CATEGORICAL = "categorical"
    ENCODED = "encoded"
    CUSTOM = "custom"
    TASK = "task"


class ParameterSpec(BaseModel):
    """Specification for a single parameter in the search space.

    Parameters define the dimensions of the experimental search space.
    Each parameter has a name, a kind, and kind-specific configuration.
    """

    name: str = Field(..., description="Human-readable parameter name")
    kind: ParamKind = Field(..., description="Parameter type")
    values: list[float | int | str] | None = Field(
        default=None, description="Allowed values for discrete/categorical parameters"
    )
    bounds: tuple[float, float] | None = Field(
        default=None, description="(lower, upper) bounds for continuous parameters"
    )
    tolerance: float = Field(
        default=0.0, description="Tolerance for discrete numerical parameters"
    )
    encoder: str | None = Field(
        default=None,
        description="Named encoder from registry (e.g. 'ohe', 'smiles_mordred', 'protein_esm')",
    )
    encoder_config: dict | None = Field(
        default=None, description="Optional encoder hyperparameters"
    )
    data: dict[str, str] | None = Field(
        default=None,
        description="Label→raw representation mapping (e.g. label→SMILES, label→amino acid sequence)",
    )
    active_values: list[float | int | str] | None = Field(
        default=None,
        description="For TASK parameters: which task values are active for optimization",
    )

    @model_validator(mode="after")
    def validate_kind_specific_fields(self) -> ParameterSpec:
        """Validate that required fields are present for each parameter kind."""
        if self.kind in (ParamKind.NUMERICAL_DISCRETE, ParamKind.CATEGORICAL):
            if self.values is None:
                raise ValueError(
                    f"Parameter '{self.name}' of kind '{self.kind.value}' requires 'values'"
                )
        if self.kind == ParamKind.NUMERICAL_CONTINUOUS:
            if self.bounds is None:
                raise ValueError(
                    f"Parameter '{self.name}' of kind 'numerical_continuous' requires 'bounds'"
                )
            if self.bounds[0] >= self.bounds[1]:
                raise ValueError(
                    f"Parameter '{self.name}' bounds: lower ({self.bounds[0]}) must be < upper ({self.bounds[1]})"
                )
        if self.kind == ParamKind.ENCODED:
            if self.encoder is None:
                raise ValueError(
                    f"Parameter '{self.name}' of kind 'encoded' requires an 'encoder' name"
                )
        if self.kind == ParamKind.TASK:
            if self.values is None:
                raise ValueError(
                    f"Parameter '{self.name}' of kind 'task' requires 'values' (task names)"
                )
        return self

    @property
    def n_categories(self) -> int:
        """Number of categories for discrete/categorical parameters."""
        if self.values is None:
            raise ValueError(f"Parameter '{self.name}' has no values")
        return len(self.values)

    @property
    def is_continuous(self) -> bool:
        return self.kind == ParamKind.NUMERICAL_CONTINUOUS

    @property
    def is_discrete(self) -> bool:
        return self.kind in (ParamKind.NUMERICAL_DISCRETE, ParamKind.CATEGORICAL)

    @property
    def is_task(self) -> bool:
        return self.kind == ParamKind.TASK

    @property
    def active_task_values(self) -> list[float | int | str]:
        """Get the active task values (all values if active_values is None)."""
        if self.active_values is not None:
            return self.active_values
        return self.values or []
