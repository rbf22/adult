"""In-memory campaign store for dev/testing."""

from __future__ import annotations

import uuid

from axiom.models.campaign import CampaignConfig, CampaignState, CampaignSummary


class InMemoryStore:
    """In-memory campaign store. Suitable for dev, testing, and single-session MCP stdio."""

    def __init__(self) -> None:
        self._campaigns: dict[str, CampaignState] = {}

    async def create(self, config: CampaignConfig) -> str:
        campaign_id = str(uuid.uuid4())
        state = CampaignState(id=campaign_id, config=config)
        self._campaigns[campaign_id] = state
        return campaign_id

    async def get(self, campaign_id: str) -> CampaignState:
        if campaign_id not in self._campaigns:
            raise KeyError(f"Campaign '{campaign_id}' not found")
        return self._campaigns[campaign_id]

    async def update(self, campaign_id: str, state: CampaignState) -> None:
        if campaign_id not in self._campaigns:
            raise KeyError(f"Campaign '{campaign_id}' not found")
        state.touch()
        self._campaigns[campaign_id] = state

    async def delete(self, campaign_id: str) -> None:
        if campaign_id not in self._campaigns:
            raise KeyError(f"Campaign '{campaign_id}' not found")
        del self._campaigns[campaign_id]

    async def list(self) -> list[CampaignSummary]:
        return [
            CampaignSummary(
                id=state.id,
                name=state.config.name,
                iteration=state.iteration,
                n_measurements=len(state.measurements),
                best_value=state.best_value,
                created_at=state.created_at,
            )
            for state in self._campaigns.values()
        ]
