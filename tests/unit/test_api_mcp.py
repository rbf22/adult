"""Tests for FastAPI REST API and MCP server."""

import pytest
import json
from httpx import AsyncClient, ASGITransport

from axiom.api.app import create_app
from axiom.mcp.server import AxiomMCPServer
from axiom.models.parameters import ParameterSpec, ParamKind
from axiom.models.searchspace import SearchSpaceConfig
from axiom.models.targets import NumericalTarget, TargetMode
from axiom.models.objectives import ObjectiveConfig, ObjectiveKind
from axiom.models.recommenders import RecommenderConfig, RecommenderKind
from axiom.models.campaign import CampaignConfig


# ── Test fixtures ──────────────────────────────────────────────────

def make_config(name: str = "test") -> CampaignConfig:
    return CampaignConfig(
        name=name,
        search_space=SearchSpaceConfig(parameters=[
            ParameterSpec(name="a", kind=ParamKind.CATEGORICAL, values=["x", "y", "z"]),
            ParameterSpec(name="b", kind=ParamKind.NUMERICAL_DISCRETE, values=[1, 2, 3]),
        ]),
        objective=ObjectiveConfig(
            kind=ObjectiveKind.SINGLE,
            target=NumericalTarget(name="yield", mode=TargetMode.MAX),
        ),
        recommender=RecommenderConfig(kind=RecommenderKind.RANDOM, seed=42),
    )


def config_dict(name: str = "test") -> dict:
    return make_config(name).model_dump(mode="json")


# ── FastAPI Tests ──────────────────────────────────────────────────

class TestFastAPI:
    @pytest.fixture
    async def client(self):
        app = create_app()
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c

    async def test_health(self, client):
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    async def test_create_campaign(self, client):
        resp = await client.post("/campaigns", json=config_dict("api_test"))
        assert resp.status_code == 201
        data = resp.json()
        assert data["config"]["name"] == "api_test"
        assert data["iteration"] == 0
        assert data["id"]

    async def test_list_campaigns(self, client):
        await client.post("/campaigns", json=config_dict("c1"))
        await client.post("/campaigns", json=config_dict("c2"))
        resp = await client.get("/campaigns")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 2

    async def test_get_campaign(self, client):
        create = await client.post("/campaigns", json=config_dict("get_test"))
        cid = create.json()["id"]
        resp = await client.get(f"/campaigns/{cid}")
        assert resp.status_code == 200
        assert resp.json()["id"] == cid

    async def test_get_campaign_not_found(self, client):
        resp = await client.get("/campaigns/nonexistent")
        assert resp.status_code == 404

    async def test_delete_campaign(self, client):
        create = await client.post("/campaigns", json=config_dict("del_test"))
        cid = create.json()["id"]
        resp = await client.delete(f"/campaigns/{cid}")
        assert resp.status_code == 204
        # Verify deleted
        resp2 = await client.get(f"/campaigns/{cid}")
        assert resp2.status_code == 404

    async def test_recommend(self, client):
        create = await client.post("/campaigns", json=config_dict("rec_test"))
        cid = create.json()["id"]
        resp = await client.post(f"/campaigns/{cid}/recommend?batch_size=2")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["recommendations"]) == 2
        assert data["iteration"] == 0  # iteration increments on add_measurements

    async def test_add_measurements(self, client):
        create = await client.post("/campaigns", json=config_dict("meas_test"))
        cid = create.json()["id"]
        resp = await client.post(
            f"/campaigns/{cid}/measurements",
            json=[
                {"a": "x", "b": 1, "yield": 5.0},
                {"a": "y", "b": 2, "yield": 8.0},
            ],
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["n_measurements"] == 2
        assert data["best_value"] == 8.0

    async def test_get_summary(self, client):
        create = await client.post("/campaigns", json=config_dict("sum_test"))
        cid = create.json()["id"]
        await client.post(
            f"/campaigns/{cid}/measurements",
            json=[{"a": "x", "b": 1, "yield": 5.0}],
        )
        resp = await client.get(f"/campaigns/{cid}/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["n_measurements"] == 1
        assert data["best_value"] == 5.0

    async def test_clear_measurements(self, client):
        create = await client.post("/campaigns", json=config_dict("clear_test"))
        cid = create.json()["id"]
        await client.post(
            f"/campaigns/{cid}/measurements",
            json=[{"a": "x", "b": 1, "yield": 5.0}],
        )
        resp = await client.post(f"/campaigns/{cid}/clear")
        assert resp.status_code == 200
        resp2 = await client.get(f"/campaigns/{cid}/summary")
        assert resp2.json()["n_measurements"] == 0

    async def test_save_load(self, client, tmp_path):
        create = await client.post("/campaigns", json=config_dict("save_test"))
        cid = create.json()["id"]
        await client.post(
            f"/campaigns/{cid}/measurements",
            json=[{"a": "x", "b": 1, "yield": 5.0}],
        )
        path = str(tmp_path / "api_campaign.json")
        resp = await client.post(f"/campaigns/{cid}/save?path={path}")
        assert resp.status_code == 200

        resp2 = await client.post(f"/campaigns/load?path={path}")
        assert resp2.status_code == 200
        assert resp2.json()["config"]["name"] == "save_test"

    async def test_full_workflow(self, client):
        """Create → recommend → add measurements → recommend again → summary."""
        create = await client.post("/campaigns", json=config_dict("workflow"))
        cid = create.json()["id"]

        # Initial recommendations
        rec1 = await client.post(f"/campaigns/{cid}/recommend?batch_size=2")
        assert len(rec1.json()["recommendations"]) == 2

        # Add measurements
        meas = await client.post(
            f"/campaigns/{cid}/measurements",
            json=[{"a": "x", "b": 1, "yield": 5.0}, {"a": "y", "b": 2, "yield": 8.0}],
        )
        assert meas.json()["best_value"] == 8.0

        # Recommend again
        rec2 = await client.post(f"/campaigns/{cid}/recommend?batch_size=1")
        assert len(rec2.json()["recommendations"]) == 1

        # Summary
        summary = await client.get(f"/campaigns/{cid}/summary")
        data = summary.json()
        assert data["n_measurements"] == 2
        assert data["best_value"] == 8.0


# ── MCP Server Tests ───────────────────────────────────────────────

class TestMCPServer:
    @pytest.fixture
    def server(self):
        return AxiomMCPServer()

    def test_list_tools(self, server):
        tools = server.list_tools()
        names = [t["name"] for t in tools]
        assert "create_campaign" in names
        assert "recommend" in names
        assert "add_measurements" in names
        assert "maximize" in names
        assert "minimize" in names
        assert len(names) == 12

    async def test_create_campaign(self, server):
        result = await server.call_tool("create_campaign", config=config_dict("mcp_test"))
        assert result["config"]["name"] == "mcp_test"
        assert result["id"]

    async def test_list_campaigns(self, server):
        await server.call_tool("create_campaign", config=config_dict("mcp1"))
        await server.call_tool("create_campaign", config=config_dict("mcp2"))
        result = await server.call_tool("list_campaigns")
        assert len(result) == 2

    async def test_get_campaign(self, server):
        created = await server.call_tool("create_campaign", config=config_dict("mcp_get"))
        cid = created["id"]
        result = await server.call_tool("get_campaign", campaign_id=cid)
        assert result["id"] == cid

    async def test_recommend(self, server):
        created = await server.call_tool("create_campaign", config=config_dict("mcp_rec"))
        cid = created["id"]
        result = await server.call_tool("recommend", campaign_id=cid, batch_size=2)
        assert len(result["recommendations"]) == 2
        assert result["iteration"] == 0  # iteration increments on add_measurements

    async def test_add_measurements(self, server):
        created = await server.call_tool("create_campaign", config=config_dict("mcp_meas"))
        cid = created["id"]
        result = await server.call_tool(
            "add_measurements",
            campaign_id=cid,
            measurements=[{"a": "x", "b": 1, "yield": 5.0}, {"a": "y", "b": 2, "yield": 8.0}],
        )
        assert result["n_measurements"] == 2
        assert result["best_value"] == 8.0

    async def test_get_summary(self, server):
        created = await server.call_tool("create_campaign", config=config_dict("mcp_sum"))
        cid = created["id"]
        await server.call_tool(
            "add_measurements",
            campaign_id=cid,
            measurements=[{"a": "x", "b": 1, "yield": 5.0}],
        )
        result = await server.call_tool("get_summary", campaign_id=cid)
        assert result["n_measurements"] == 1
        assert result["best_value"] == 5.0

    async def test_clear_measurements(self, server):
        created = await server.call_tool("create_campaign", config=config_dict("mcp_clear"))
        cid = created["id"]
        await server.call_tool(
            "add_measurements",
            campaign_id=cid,
            measurements=[{"a": "x", "b": 1, "yield": 5.0}],
        )
        await server.call_tool("clear_measurements", campaign_id=cid)
        result = await server.call_tool("get_summary", campaign_id=cid)
        assert result["n_measurements"] == 0

    async def test_delete_campaign(self, server):
        created = await server.call_tool("create_campaign", config=config_dict("mcp_del"))
        cid = created["id"]
        await server.call_tool("delete_campaign", campaign_id=cid)
        with pytest.raises(KeyError):
            await server.call_tool("get_campaign", campaign_id=cid)

    async def test_maximize(self, server):
        result = await server.call_tool(
            "maximize",
            name="mcp_max",
            parameters=[
                {"name": "x", "kind": "categorical", "values": ["a", "b", "c"]},
            ],
            target_name="output",
            seed=42,
        )
        assert result["config"]["name"] == "mcp_max"
        assert result["config"]["objective"]["kind"] == "single"

    async def test_minimize(self, server):
        result = await server.call_tool(
            "minimize",
            name="mcp_min",
            parameters=[
                {"name": "x", "kind": "numerical_continuous", "bounds": [0.0, 10.0]},
            ],
            target_name="error",
            seed=42,
        )
        assert result["config"]["name"] == "mcp_min"

    async def test_save_load(self, server, tmp_path):
        created = await server.call_tool("create_campaign", config=config_dict("mcp_save"))
        cid = created["id"]
        await server.call_tool(
            "add_measurements",
            campaign_id=cid,
            measurements=[{"a": "x", "b": 1, "yield": 5.0}],
        )
        path = str(tmp_path / "mcp_campaign.json")
        await server.call_tool("save_campaign", campaign_id=cid, path=path)
        result = await server.call_tool("load_campaign", path=path)
        assert result["config"]["name"] == "mcp_save"
        assert result["best_value"] == 5.0

    async def test_full_workflow(self, server):
        """Create → recommend → measure → recommend → summary."""
        created = await server.call_tool("create_campaign", config=config_dict("mcp_workflow"))
        cid = created["id"]

        rec1 = await server.call_tool("recommend", campaign_id=cid, batch_size=2)
        assert len(rec1["recommendations"]) == 2

        meas = await server.call_tool(
            "add_measurements",
            campaign_id=cid,
            measurements=[{"a": "x", "b": 1, "yield": 5.0}, {"a": "y", "b": 2, "yield": 8.0}],
        )
        assert meas["best_value"] == 8.0

        rec2 = await server.call_tool("recommend", campaign_id=cid, batch_size=1)
        assert len(rec2["recommendations"]) == 1

        summary = await server.call_tool("get_summary", campaign_id=cid)
        assert summary["n_measurements"] == 2
        assert summary["best_value"] == 8.0

    def test_unknown_tool(self, server):
        with pytest.raises(KeyError, match="Unknown tool"):
            import asyncio
            asyncio.run(server.call_tool("nonexistent_tool"))
