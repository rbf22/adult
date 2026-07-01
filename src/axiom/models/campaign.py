"""Campaign configuration and state models."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, Field, field_validator

from axiom.models.searchspace import SearchSpaceConfig
from axiom.models.objectives import ObjectiveConfig
from axiom.models.surrogates import SurrogateConfig
from axiom.models.recommenders import RecommenderConfig


class Measurement(BaseModel):
    """A single experimental measurement."""

    params: dict[str, float | int | str] = Field(
        ..., description="Parameter values for this experiment"
    )
    targets: dict[str, float] = Field(
        ..., description="Measured target values"
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="When the measurement was recorded",
    )
    metadata: dict[str, str] = Field(
        default_factory=dict,
        description="Optional metadata (operator, equipment, notes, etc.)",
    )


class PendingExperiment(BaseModel):
    """An experiment that has been recommended but not yet measured."""

    params: dict[str, float | int | str] = Field(
        ..., description="Parameter values for the pending experiment"
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="When the experiment was marked pending",
    )
    expires_at: str | None = Field(
        default=None,
        description="ISO timestamp when pending experiment should auto-expire",
    )


class CampaignConfig(BaseModel):
    """Configuration for a BO campaign.

    A campaign ties together a search space, an objective, a recommender,
    and a surrogate model. Once created, the campaign accumulates measurements
    and produces recommendations.
    """

    name: str = Field(..., description="Human-readable campaign name")
    search_space: SearchSpaceConfig = Field(..., description="Search space configuration")
    objective: ObjectiveConfig = Field(..., description="Optimization objective")
    recommender: RecommenderConfig = Field(
        default_factory=lambda: RecommenderConfig(kind=RecommenderKind.BAYESIAN)
    )
    surrogate: SurrogateConfig = Field(
        default_factory=lambda: SurrogateConfig(kind=SurrogateKind.GP)
    )
    metadata: dict[str, str] = Field(
        default_factory=dict, description="Optional metadata (project, user, etc.)"
    )


class CampaignState(BaseModel):
    """Mutable state of a campaign.

    Tracks all measurements, pending experiments, iteration count,
    and the best value found so far.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    config: CampaignConfig
    measurements: list[Measurement] = Field(default_factory=list)
    pending: list[PendingExperiment] = Field(default_factory=list)
    iteration: int = 0
    best_value: float | None = None
    best_params: dict[str, float | int | str] | None = None
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def touch(self) -> None:
        """Update the updated_at timestamp."""
        self.updated_at = datetime.now(timezone.utc).isoformat()


class CampaignSummary(BaseModel):
    """Summary of a campaign for listing purposes."""

    id: str
    name: str
    iteration: int
    n_measurements: int
    best_value: float | None = None
    created_at: str


# Need these imports for the default_factory lambdas above
from axiom.models.recommenders import RecommenderKind  # noqa: E402
from axiom.models.surrogates import SurrogateKind  # noqa: E402
