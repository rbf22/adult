"""File-backed campaign store for persistent storage across restarts."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

from axiom.models.campaign import CampaignConfig, CampaignState, CampaignSummary


class DiskStore:
    """File-backed campaign store.

    Each campaign is stored as a JSON file in a directory.
    Suitable for production use and persistence across restarts.
    """

    def __init__(self, base_dir: str | Path) -> None:
        """Initialize the disk store.

        Args:
            base_dir: Directory to store campaign JSON files.
        """
        self._base_dir = Path(base_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def _campaign_path(self, campaign_id: str) -> Path:
        return self._base_dir / f"{campaign_id}.json"

    def _index_path(self) -> Path:
        return self._base_dir / "_index.json"

    def _load_index(self) -> dict[str, dict]:
        """Load the index mapping campaign IDs to metadata."""
        path = self._index_path()
        if path.exists():
            with open(path) as f:
                return json.load(f)
        return {}

    def _save_index(self, index: dict[str, dict]) -> None:
        with open(self._index_path(), "w") as f:
            json.dump(index, f, indent=2)

    async def create(self, config: CampaignConfig) -> str:
        campaign_id = str(uuid.uuid4())
        state = CampaignState(id=campaign_id, config=config)

        # Write campaign file
        path = self._campaign_path(campaign_id)
        with open(path, "w") as f:
            json.dump(state.model_dump(mode="json"), f, indent=2)

        # Update index
        index = self._load_index()
        index[campaign_id] = {
            "name": config.name,
            "created_at": state.created_at,
        }
        self._save_index(index)

        return campaign_id

    async def get(self, campaign_id: str) -> CampaignState:
        path = self._campaign_path(campaign_id)
        if not path.exists():
            raise KeyError(f"Campaign '{campaign_id}' not found")
        with open(path) as f:
            data = json.load(f)
        return CampaignState.model_validate(data)

    async def update(self, campaign_id: str, state: CampaignState) -> None:
        path = self._campaign_path(campaign_id)
        if not path.exists():
            raise KeyError(f"Campaign '{campaign_id}' not found")
        state.touch()
        with open(path, "w") as f:
            json.dump(state.model_dump(mode="json"), f, indent=2)

        # Update index name if changed
        index = self._load_index()
        if campaign_id in index:
            index[campaign_id]["name"] = state.config.name
            self._save_index(index)

    async def delete(self, campaign_id: str) -> None:
        path = self._campaign_path(campaign_id)
        if not path.exists():
            raise KeyError(f"Campaign '{campaign_id}' not found")
        os.remove(path)

        index = self._load_index()
        index.pop(campaign_id, None)
        self._save_index(index)

    async def list(self) -> list[CampaignSummary]:
        index = self._load_index()
        summaries = []
        for campaign_id, meta in index.items():
            try:
                state = await self.get(campaign_id)
                summaries.append(
                    CampaignSummary(
                        id=state.id,
                        name=state.config.name,
                        iteration=state.iteration,
                        n_measurements=len(state.measurements),
                        best_value=state.best_value,
                        created_at=state.created_at,
                    )
                )
            except (KeyError, Exception):
                # Skip corrupted/missing campaigns
                continue
        return summaries
