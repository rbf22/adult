"""JSON serialization for campaigns using Pydantic."""

from __future__ import annotations

from axiom.models.campaign import CampaignState


def serialize_campaign(state: CampaignState) -> str:
    """Serialize a campaign state to a JSON string.

    Args:
        state: Campaign state to serialize.

    Returns:
        JSON string representation.
    """
    return state.model_dump_json(indent=2)


def deserialize_campaign(json_str: str) -> CampaignState:
    """Deserialize a campaign state from a JSON string.

    Args:
        json_str: JSON string representation.

    Returns:
        CampaignState object.
    """
    return CampaignState.model_validate_json(json_str)
