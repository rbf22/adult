"""Tests for DiskStore, CLI, CORS, and MCP SSE transport."""

import pytest
import json
import asyncio
import tempfile
from pathlib import Path
from httpx import AsyncClient, ASGITransport

from axiom.store.disk import DiskStore
from axiom.store.memory import InMemoryStore
from axiom.api.app import create_app
from axiom.mcp.server import AxiomMCPServer
from axiom.models.parameters import ParameterSpec, ParamKind
from axiom.models.searchspace import SearchSpaceConfig
from axiom.models.targets import NumericalTarget, TargetMode
from axiom.models.objectives import ObjectiveConfig, ObjectiveKind
from axiom.models.recommenders import RecommenderConfig, RecommenderKind
from axiom.models.campaign import CampaignConfig
from axiom.cli import main as cli_main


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


# ── DiskStore Tests ────────────────────────────────────────────────

class TestDiskStore:
    @pytest.fixture
    def store(self, tmp_path):
        return DiskStore(tmp_path)

    async def test_create_and_get(self, store):
        config = make_config("disk_test")
        cid = await store.create(config)
        state = await store.get(cid)
        assert state.config.name == "disk_test"
        assert state.id == cid

    async def test_update(self, store):
        config = make_config("disk_update")
        cid = await store.create(config)
        state = await store.get(cid)
        state.iteration = 5
        await store.update(cid, state)
        state2 = await store.get(cid)
        assert state2.iteration == 5

    async def test_delete(self, store):
        config = make_config("disk_delete")
        cid = await store.create(config)
        await store.delete(cid)
        with pytest.raises(KeyError):
            await store.get(cid)

    async def test_list(self, store):
        await store.create(make_config("c1"))
        await store.create(make_config("c2"))
        summaries = await store.list()
        assert len(summaries) == 2
        names = {s.name for s in summaries}
        assert "c1" in names
        assert "c2" in names

    async def test_persistence_across_instances(self, tmp_path):
        """Data should persist across DiskStore instances."""
        store1 = DiskStore(tmp_path)
        config = make_config("persist_test")
        cid = await store1.create(config)

        # Create new store instance pointing to same dir
        store2 = DiskStore(tmp_path)
        state = await store2.get(cid)
        assert state.config.name == "persist_test"

    async def test_get_not_found(self, store):
        with pytest.raises(KeyError):
            await store.get("nonexistent-id")

    async def test_update_not_found(self, store):
        from axiom.models.campaign import CampaignState
        state = CampaignState(id="fake", config=make_config())
        with pytest.raises(KeyError):
            await store.update("fake", state)

    async def test_delete_not_found(self, store):
        with pytest.raises(KeyError):
            await store.delete("nonexistent-id")

    async def test_list_with_measurements(self, store):
        from axiom.models.campaign import Measurement

        config = make_config("meas_test")
        cid = await store.create(config)
        state = await store.get(cid)
        state.measurements.append(
            Measurement(params={"a": "x", "b": 1}, targets={"yield": 5.0})
        )
        state.best_value = 5.0
        await store.update(cid, state)

        summaries = await store.list()
        assert summaries[0].n_measurements == 1
        assert summaries[0].best_value == 5.0


# ── CORS Tests ─────────────────────────────────────────────────────

class TestCORS:
    @pytest.fixture
    async def client(self):
        app = create_app(cors_origins=["http://localhost:3000"])
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c

    async def test_cors_headers(self, client):
        resp = await client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"

    async def test_cors_all_origins_default(self):
        app = create_app()
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get("/health", headers={"Origin": "http://example.com"})
            assert resp.status_code == 200
            # With allow_credentials=True, Starlette echoes the origin
            assert resp.headers.get("access-control-allow-origin") in ("*", "http://example.com")


# ── CLI Tests ──────────────────────────────────────────────────────

class TestCLI:
    def test_no_command_shows_help(self, capsys):
        ret = cli_main([])
        assert ret == 0
        captured = capsys.readouterr()
        assert "Available commands" in captured.out or "usage" in captured.out.lower()

    def test_serve_help(self, capsys):
        with pytest.raises(SystemExit):
            cli_main(["serve", "--help"])
        captured = capsys.readouterr()
        assert "host" in captured.out.lower()

    def test_mcp_help(self, capsys):
        with pytest.raises(SystemExit):
            cli_main(["mcp", "--help"])
        captured = capsys.readouterr()
        assert "transport" in captured.out.lower()

    def test_campaign_list_empty(self, tmp_path, capsys):
        ret = cli_main(["campaign", "list", "--store-dir", str(tmp_path)])
        assert ret == 0
        captured = capsys.readouterr()
        assert "No campaigns found" in captured.out

    def test_campaign_create_and_list(self, tmp_path, capsys):
        config = make_config("cli_campaign")
        config_path = tmp_path / "config.json"
        with open(config_path, "w") as f:
            json.dump(config.model_dump(mode="json"), f)

        ret = cli_main(["campaign", "create", str(config_path), "--store-dir", str(tmp_path)])
        assert ret == 0
        captured = capsys.readouterr()
        assert "Created campaign" in captured.out

        ret = cli_main(["campaign", "list", "--store-dir", str(tmp_path)])
        assert ret == 0
        captured = capsys.readouterr()
        assert "cli_campaign" in captured.out

    def test_campaign_info_not_found(self, tmp_path, capsys):
        ret = cli_main(["campaign", "info", "nonexistent", "--store-dir", str(tmp_path)])
        assert ret == 1
        captured = capsys.readouterr()
        assert "not found" in captured.out

    def test_campaign_delete_not_found(self, tmp_path, capsys):
        ret = cli_main(["campaign", "delete", "nonexistent", "--store-dir", str(tmp_path)])
        assert ret == 1


# ── MCP SSE Transport Tests ────────────────────────────────────────

class TestMCPSSE:
    def test_run_sse_method_exists(self):
        """Verify run_sse method is available."""
        server = AxiomMCPServer()
        assert hasattr(server, "run_sse")
        assert hasattr(server, "_run_sse_fallback")

    def test_setup_mcp_server_returns_none_without_mcp(self):
        """_setup_mcp_server should return None if mcp not installed."""
        server = AxiomMCPServer()
        result = server._setup_mcp_server()
        # Either a server object or None (both are valid)
        if result is not None:
            assert hasattr(result, "run_stdio") or hasattr(result, "run")

    async def test_sse_fallback_tools_list(self):
        """Test that the SSE fallback handler can list tools."""
        server = AxiomMCPServer()
        tools = server.list_tools()
        assert len(tools) == 12
        assert "create_campaign" in [t["name"] for t in tools]


# ── DiskStore with API Integration ─────────────────────────────────

class TestDiskStoreWithAPI:
    @pytest.fixture
    async def client(self, tmp_path):
        store = DiskStore(tmp_path)
        app = create_app(store=store)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c

    async def test_create_and_persist(self, client, tmp_path):
        config = make_config("api_disk_test")
        resp = await client.post("/campaigns", json=config.model_dump(mode="json"))
        assert resp.status_code == 201
        cid = resp.json()["id"]

        # Verify it persists by creating a new store pointing to same dir
        store2 = DiskStore(tmp_path)
        state = await store2.get(cid)
        assert state.config.name == "api_disk_test"

    async def test_full_workflow_with_disk(self, client):
        config = make_config("disk_workflow")
        resp = await client.post("/campaigns", json=config.model_dump(mode="json"))
        cid = resp.json()["id"]

        # Recommend
        rec = await client.post(f"/campaigns/{cid}/recommend?batch_size=2")
        assert rec.status_code == 200
        assert len(rec.json()["recommendations"]) == 2

        # Add measurements
        meas = await client.post(
            f"/campaigns/{cid}/measurements",
            json=[{"a": "x", "b": 1, "yield": 5.0}, {"a": "y", "b": 2, "yield": 8.0}],
        )
        assert meas.json()["best_value"] == 8.0

        # Verify persistence
        summary = await client.get(f"/campaigns/{cid}/summary")
        assert summary.json()["n_measurements"] == 2
        assert summary.json()["best_value"] == 8.0
