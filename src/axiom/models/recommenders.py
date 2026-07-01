"""Recommender configuration."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class RecommenderKind(str, Enum):
    """Kind of recommender strategy."""

    BAYESIAN = "bayesian"
    RANDOM = "random"
    FPS = "fps"
    TWO_PHASE = "two_phase"
    SEQUENTIAL = "sequential"
    META = "meta"
    KMEANS = "kmeans"
    PAM = "pam"
    GMM = "gmm"
    ACTIVE_LEARNING = "active_learning"
    BANDIT = "bandit"
    HYBRID = "hybrid"
    CONTINUOUS = "continuous"


class RecommenderConfig(BaseModel):
    """Configuration for the recommender strategy.

    The recommender decides which experiments to suggest next based on
    the surrogate model's predictions and the acquisition function.
    """

    kind: RecommenderKind = Field(
        default=RecommenderKind.BAYESIAN, description="Recommender strategy"
    )
    acquisition: str = Field(default="ei", description="Acquisition function: 'ei', 'ucb', 'poi', 'ts'")
    exploration_weight: float = Field(
        default=0.1, description="Exploration weight for UCB"
    )
    n_initial: int = Field(
        default=5, description="Number of initial random samples (for two_phase)"
    )
    allow_repeated: bool = Field(
        default=False, description="Allow recommending already-measured candidates"
    )
    allow_pending: bool = Field(
        default=True, description="Allow recommending candidates that are pending"
    )
    batch_size: int = Field(default=1, description="Default batch size for recommendations")
    seed: int | None = Field(default=None, description="Random seed for reproducibility")
    initial_recommender: RecommenderConfig | None = Field(
        default=None,
        description="Optional nested initial recommender config for two_phase mode",
        exclude=True,
    )
    pending_timeout_seconds: float | None = Field(
        default=None,
        description="Auto-expire pending experiments after this many seconds",
    )
