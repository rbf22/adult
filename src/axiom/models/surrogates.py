"""Surrogate model configuration."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class SurrogateKind(str, Enum):
    """Kind of surrogate model."""

    GP = "gp"
    RF = "rf"
    NGB = "ngboost"
    ONNX = "onnx"
    CUSTOM = "custom"


class SurrogateConfig(BaseModel):
    """Configuration for the surrogate model.

    The surrogate model approximates the objective function and is used
    by the recommender to score candidates.
    """

    kind: SurrogateKind = Field(default=SurrogateKind.GP, description="Surrogate model type")
    kernel: str = Field(default="matern_5_2", description="Kernel name for GP surrogate")
    length_scale: float | list[float] | None = Field(
        default=None, description="Initial length scale(s) for the kernel"
    )
    noise: float = Field(default=1e-6, description="Observation noise variance")
    normalize: bool = Field(default=True, description="Normalize inputs before fitting")
    n_estimators: int = Field(default=100, description="Number of trees (for RF)")
    max_depth: int | None = Field(default=None, description="Max tree depth (for RF)")
    custom_module: str | None = Field(
        default=None, description="Module path for custom surrogate"
    )
    custom_class: str | None = Field(
        default=None, description="Class name for custom surrogate"
    )
    custom_params: dict | None = Field(
        default=None, description="Parameters for custom surrogate"
    )
