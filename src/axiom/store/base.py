"""Abstract campaign store protocol."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from axiom.models.campaign import CampaignConfig, CampaignState, CampaignSummary


@runtime_checkable
class CampaignStore(Protocol):
    """Protocol for campaign persistence stores."""

    async def create(self, config: CampaignConfig) -> str:
        """Create a new campaign and return its ID."""
        ...

    async def get(self, campaign_id: str) -> CampaignState:
        """Get campaign state by ID."""
        ...

    async def update(self, campaign_id: str, state: CampaignState) -> None:
        """Update campaign state."""
        ...

    async def delete(self, campaign_id: str) -> None:
        """Delete a campaign."""
        ...

    async def list(self) -> list[CampaignSummary]:
        """List all campaign summaries."""
        ...
