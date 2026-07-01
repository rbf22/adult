"""Search space configuration model."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from axiom.models.parameters import ParameterSpec
from axiom.models.constraints import ConstraintSpec


class SearchSpaceConfig(BaseModel):
    """Configuration for the experimental search space.

    The search space is defined by a list of parameters and optional constraints.
    Discrete parameters contribute to a finite candidate set (Cartesian product),
    while continuous parameters are sampled within their bounds.
    """

    parameters: list[ParameterSpec] = Field(
        ..., description="List of parameter specifications"
    )
    constraints: list[ConstraintSpec] = Field(
        default_factory=list, description="Optional constraints on valid parameter combinations"
    )

    @model_validator(mode="after")
    def validate_unique_names(self) -> SearchSpaceConfig:
        names = [p.name for p in self.parameters]
        if len(names) != len(set(names)):
            dupes = [n for n in names if names.count(n) > 1]
            raise ValueError(f"Duplicate parameter names: {set(dupes)}")
        return self

    @model_validator(mode="after")
    def validate_constraints_reference_valid_params(self) -> SearchSpaceConfig:
        """Check that all constraint parameters exist in the search space."""
        param_names = {p.name for p in self.parameters}
        for c in self.constraints:
            for pname in c.parameters:
                if pname not in param_names:
                    raise ValueError(
                        f"Constraint of kind '{c.kind}' references unknown parameter '{pname}'"
                    )
        return self

    @property
    def parameter_names(self) -> list[str]:
        return [p.name for p in self.parameters]

    @property
    def discrete_parameters(self) -> list[ParameterSpec]:
        return [p for p in self.parameters if p.is_discrete]

    @property
    def continuous_parameters(self) -> list[ParameterSpec]:
        return [p for p in self.parameters if p.is_continuous]

    @property
    def encoded_parameters(self) -> list[ParameterSpec]:
        from axiom.models.parameters import ParamKind

        return [p for p in self.parameters if p.kind == ParamKind.ENCODED]

    @property
    def task_parameters(self) -> list[ParameterSpec]:
        return [p for p in self.parameters if p.is_task]

    @property
    def n_discrete_candidates(self) -> int:
        """Number of candidates from the Cartesian product of discrete parameters."""
        import math

        disc = self.discrete_parameters + self.encoded_parameters + self.task_parameters
        if not disc:
            return 1
        return math.prod(p.n_categories for p in disc)
