"""FastAPI application for axiom BO engine.

Provides REST endpoints for campaign management:
- Create/list/get/delete campaigns
- Recommend experiments
- Add measurements
- Get campaign state/summary
- Save/load campaigns to disk
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from axiom.engine.campaign import Campaign
from axiom.models.campaign import CampaignConfig, CampaignState, CampaignSummary
from axiom.store.base import CampaignStore
from axiom.store.memory import InMemoryStore


def create_app(
    store: CampaignStore | None = None,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Create a FastAPI application.

    Args:
        store: Campaign persistence store. Defaults to InMemoryStore.
        cors_origins: List of allowed CORS origins. Use ["*"] for all.
            Defaults to ["*"] for dev convenience.

    Returns:
        Configured FastAPI application.
    """
    if store is None:
        store = InMemoryStore()

    if cors_origins is None:
        cors_origins = ["*"]

    app = FastAPI(
        title="Axiom BO Engine",
        description="Modular Bayesian Design of Experiments engine with Rust acceleration",
        version="0.1.0",
    )
    app.state.store = store

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Campaign CRUD ──────────────────────────────────────────────

    @app.post("/campaigns", response_model=CampaignState, status_code=status.HTTP_201_CREATED)
    async def create_campaign(config: CampaignConfig) -> CampaignState:
        """Create a new BO campaign."""
        campaign_id = await store.create(config)
        state = await store.get(campaign_id)
        return state

    @app.get("/campaigns", response_model=list[CampaignSummary])
    async def list_campaigns() -> list[CampaignSummary]:
        """List all campaign summaries."""
        return await store.list()

    @app.get("/campaigns/{campaign_id}", response_model=CampaignState)
    async def get_campaign(campaign_id: str) -> CampaignState:
        """Get full campaign state by ID."""
        try:
            return await store.get(campaign_id)
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Campaign '{campaign_id}' not found",
            )

    @app.delete("/campaigns/{campaign_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_campaign(campaign_id: str) -> None:
        """Delete a campaign."""
        try:
            await store.delete(campaign_id)
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Campaign '{campaign_id}' not found",
            )

    # ── Campaign Operations ────────────────────────────────────────

    @app.post("/campaigns/{campaign_id}/recommend")
    async def recommend(
        campaign_id: str,
        batch_size: int = 1,
    ) -> dict[str, Any]:
        """Get experiment recommendations from a campaign.

        Args:
            campaign_id: Campaign ID.
            batch_size: Number of recommendations to generate.

        Returns:
            Dict with 'recommendations' list and 'iteration'.
        """
        try:
            state = await store.get(campaign_id)
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Campaign '{campaign_id}' not found",
            )

        campaign = Campaign(config=state.config, state=state)
        recs = campaign.recommend(batch_size=batch_size)

        # Save updated state
        await store.update(campaign_id, campaign.state)

        return {
            "recommendations": recs,
            "iteration": campaign.state.iteration,
            "pending": [p.model_dump() for p in campaign.state.pending],
        }

    @app.post("/campaigns/{campaign_id}/measurements")
    async def add_measurements(
        campaign_id: str,
        measurements: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Add measurement results to a campaign.

        Args:
            campaign_id: Campaign ID.
            measurements: List of measurement dicts with params and target values.

        Returns:
            Dict with updated 'best_value', 'n_measurements', and 'iteration'.
        """
        try:
            state = await store.get(campaign_id)
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Campaign '{campaign_id}' not found",
            )

        campaign = Campaign(config=state.config, state=state)
        campaign.add_measurements(measurements)

        await store.update(campaign_id, campaign.state)

        return {
            "best_value": campaign.best_value,
            "best_params": campaign.best_params,
            "n_measurements": campaign.n_measurements,
            "iteration": campaign.state.iteration,
        }

    @app.post("/campaigns/{campaign_id}/clear")
    async def clear_measurements(campaign_id: str) -> dict[str, Any]:
        """Clear all measurements from a campaign."""
        try:
            state = await store.get(campaign_id)
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Campaign '{campaign_id}' not found",
            )

        campaign = Campaign(config=state.config, state=state)
        campaign.clear_measurements()
        await store.update(campaign_id, campaign.state)

        return {"status": "cleared", "campaign_id": campaign_id}

    @app.get("/campaigns/{campaign_id}/summary")
    async def get_summary(campaign_id: str) -> dict[str, Any]:
        """Get a summary of a campaign."""
        try:
            state = await store.get(campaign_id)
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Campaign '{campaign_id}' not found",
            )

        return {
            "id": state.id,
            "name": state.config.name,
            "iteration": state.iteration,
            "n_measurements": len(state.measurements),
            "n_pending": len(state.pending),
            "best_value": state.best_value,
            "best_params": state.best_params,
            "created_at": state.created_at,
            "updated_at": state.updated_at,
        }

    @app.post("/campaigns/{campaign_id}/save")
    async def save_campaign(campaign_id: str, path: str) -> dict[str, str]:
        """Save a campaign to a JSON file."""
        try:
            state = await store.get(campaign_id)
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Campaign '{campaign_id}' not found",
            )

        campaign = Campaign(config=state.config, state=state)
        campaign.save(path)
        return {"status": "saved", "path": path}

    @app.post("/campaigns/load")
    async def load_campaign(path: str) -> CampaignState:
        """Load a campaign from a JSON file and add it to the store."""
        campaign = Campaign.load(path)
        await store.update(campaign.state.id, campaign.state)
        return campaign.state

    # ── Health ─────────────────────────────────────────────────────

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Health check endpoint."""
        return {"status": "ok"}

    return app
