"""MCP server implementation for axiom BO engine.

Uses the Model Context Protocol to expose BO tools to AI assistants.
Falls back to a simple tool registry if the `mcp` package is not installed.
"""

from __future__ import annotations

import json
import shutil
from typing import Any, Callable

from axiom.engine.campaign import Campaign
from axiom.models.campaign import CampaignConfig, CampaignState
from axiom.store.base import CampaignStore
from axiom.store.memory import InMemoryStore


class AxiomMCPServer:
    """MCP server exposing axiom BO tools.

    If the `mcp` package is available, this creates a real MCP server
    that can communicate via stdio or SSE. Otherwise, it provides a
    tool registry that can be called directly for testing.
    """

    def __init__(self, store: CampaignStore | None = None) -> None:
        self.store = store or InMemoryStore()
        self._tools: dict[str, dict[str, Any]] = {}
        self._handlers: dict[str, Callable] = {}
        self._mcp_server = None
        self._register_tools()

    def _register_tools(self) -> None:
        """Register all BO tools."""
        self._register_tool(
            "create_campaign",
            "Create a new Bayesian optimization campaign from a config dict",
            self._handle_create_campaign,
        )
        self._register_tool(
            "list_campaigns",
            "List all campaign summaries",
            self._handle_list_campaigns,
        )
        self._register_tool(
            "get_campaign",
            "Get full campaign state by ID",
            self._handle_get_campaign,
        )
        self._register_tool(
            "delete_campaign",
            "Delete a campaign by ID",
            self._handle_delete_campaign,
        )
        self._register_tool(
            "recommend",
            "Get experiment recommendations from a campaign",
            self._handle_recommend,
        )
        self._register_tool(
            "add_measurements",
            "Add measurement results to a campaign",
            self._handle_add_measurements,
        )
        self._register_tool(
            "clear_measurements",
            "Clear all measurements from a campaign",
            self._handle_clear_measurements,
        )
        self._register_tool(
            "get_summary",
            "Get a summary of a campaign (iteration, best value, counts)",
            self._handle_get_summary,
        )
        self._register_tool(
            "save_campaign",
            "Save a campaign to a JSON file",
            self._handle_save_campaign,
        )
        self._register_tool(
            "load_campaign",
            "Load a campaign from a JSON file",
            self._handle_load_campaign,
        )
        self._register_tool(
            "maximize",
            "Create a campaign to maximize a single target (convenience constructor)",
            self._handle_maximize,
        )
        self._register_tool(
            "minimize",
            "Create a campaign to minimize a single target (convenience constructor)",
            self._handle_minimize,
        )

    def _register_tool(
        self,
        name: str,
        description: str,
        handler: Callable,
    ) -> None:
        """Register a tool with its handler."""
        self._tools[name] = {
            "name": name,
            "description": description,
        }
        self._handlers[name] = handler

    # ── Tool Handlers ──────────────────────────────────────────────

    async def _handle_create_campaign(self, config: dict) -> dict:
        campaign_id = await self.store.create(CampaignConfig.model_validate(config))
        state = await self.store.get(campaign_id)
        return state.model_dump(mode="json")

    async def _handle_list_campaigns(self) -> list[dict]:
        summaries = await self.store.list()
        return [s.model_dump(mode="json") for s in summaries]

    async def _handle_get_campaign(self, campaign_id: str) -> dict:
        state = await self.store.get(campaign_id)
        return state.model_dump(mode="json")

    async def _handle_delete_campaign(self, campaign_id: str) -> dict:
        await self.store.delete(campaign_id)
        return {"status": "deleted", "campaign_id": campaign_id}

    async def _handle_recommend(self, campaign_id: str, batch_size: int = 1) -> dict:
        state = await self.store.get(campaign_id)
        campaign = Campaign(config=state.config, state=state)
        recs = campaign.recommend(batch_size=batch_size)
        await self.store.update(campaign_id, campaign.state)
        return {
            "recommendations": recs,
            "iteration": campaign.state.iteration,
            "pending": [p.model_dump() for p in campaign.state.pending],
        }

    async def _handle_add_measurements(
        self, campaign_id: str, measurements: list[dict]
    ) -> dict:
        state = await self.store.get(campaign_id)
        campaign = Campaign(config=state.config, state=state)
        campaign.add_measurements(measurements)
        await self.store.update(campaign_id, campaign.state)
        return {
            "best_value": campaign.best_value,
            "best_params": campaign.best_params,
            "n_measurements": campaign.n_measurements,
            "iteration": campaign.state.iteration,
        }

    async def _handle_clear_measurements(self, campaign_id: str) -> dict:
        state = await self.store.get(campaign_id)
        campaign = Campaign(config=state.config, state=state)
        campaign.clear_measurements()
        await self.store.update(campaign_id, campaign.state)
        return {"status": "cleared", "campaign_id": campaign_id}

    async def _handle_get_summary(self, campaign_id: str) -> dict:
        state = await self.store.get(campaign_id)
        return {
            "id": state.id,
            "name": state.config.name,
            "iteration": state.iteration,
            "n_measurements": len(state.measurements),
            "n_pending": len(state.pending),
            "best_value": state.best_value,
            "best_params": state.best_params,
        }

    async def _handle_save_campaign(self, campaign_id: str, path: str) -> dict:
        state = await self.store.get(campaign_id)
        campaign = Campaign(config=state.config, state=state)
        campaign.save(path)
        return {"status": "saved", "path": path}

    async def _handle_load_campaign(self, path: str) -> dict:
        campaign = Campaign.load(path)
        campaign_id = await self.store.create(campaign.config)
        campaign.state.id = campaign_id
        await self.store.update(campaign_id, campaign.state)
        return campaign.state.model_dump(mode="json")

    async def _handle_maximize(
        self,
        name: str,
        parameters: list[dict],
        target_name: str = "objective",
        seed: int | None = None,
    ) -> dict:
        from axiom.models.parameters import ParameterSpec

        params = [ParameterSpec.model_validate(p) for p in parameters]
        campaign = Campaign.maximize(
            name=name, parameters=params, target_name=target_name, seed=seed
        )
        # Add to store via create, then update with full state
        campaign_id = await self.store.create(campaign.config)
        campaign.state.id = campaign_id
        await self.store.update(campaign_id, campaign.state)
        return campaign.state.model_dump(mode="json")

    async def _handle_minimize(
        self,
        name: str,
        parameters: list[dict],
        target_name: str = "objective",
        seed: int | None = None,
    ) -> dict:
        from axiom.models.parameters import ParameterSpec

        params = [ParameterSpec.model_validate(p) for p in parameters]
        campaign = Campaign.minimize(
            name=name, parameters=params, target_name=target_name, seed=seed
        )
        campaign_id = await self.store.create(campaign.config)
        campaign.state.id = campaign_id
        await self.store.update(campaign_id, campaign.state)
        return campaign.state.model_dump(mode="json")

    # ── Tool Calling ───────────────────────────────────────────────

    async def call_tool(self, tool_name: str, **kwargs) -> Any:
        """Call a registered tool by name.

        This is the primary interface for testing and direct usage.
        """
        if tool_name not in self._handlers:
            raise KeyError(f"Unknown tool '{tool_name}'. Available: {list(self._tools.keys())}")
        return await self._handlers[tool_name](**kwargs)

    def list_tools(self) -> list[dict]:
        """List all available tools."""
        return list(self._tools.values())

    # ── MCP Protocol Server ────────────────────────────────────────

    def _setup_mcp_server(self):
        """Create and configure an MCP Server with all tools registered.

        Returns:
            Configured MCP Server instance, or None if `mcp` not installed.
        """
        try:
            import mcp.types as mcp_types
            from mcp.server import Server

            server = Server("axiom-bo")
            self._mcp_server = server

            @server.list_tools()
            async def list_tools() -> list[mcp_types.Tool]:
                return [
                    mcp_types.Tool(
                        name=tool["name"],
                        description=tool["description"],
                        inputSchema=self._get_input_schema(tool["name"]),
                    )
                    for tool in self._tools.values()
                ]

            @server.call_tool()
            async def call_tool(
                name: str, arguments: dict
            ) -> list[mcp_types.TextContent]:
                result = await self._handlers[name](**arguments)
                return [
                    mcp_types.TextContent(
                        type="text",
                        text=json.dumps(result, default=str, indent=2),
                    )
                ]

            return server
        except ImportError:
            return None

    def run_stdio(self) -> None:
        """Run the MCP server over stdio transport.

        Requires the `mcp` package. Falls back to a JSON-RPC-like
        stdio loop if `mcp` is not installed.
        """
        server = self._setup_mcp_server()
        if server is not None:
            import asyncio
            asyncio.run(server.run_stdio())
        else:
            self._run_stdio_fallback()

    def run_sse(self, host: str = "0.0.0.0", port: int = 8080) -> None:
        """Run the MCP server over SSE (Server-Sent Events) transport.

        This allows remote MCP clients to connect over HTTP.
        Requires the `mcp` package. Falls back to a simple
        HTTP server with JSON endpoints if `mcp` is not installed.

        Args:
            host: Bind address.
            port: Port to listen on.
        """
        server = self._setup_mcp_server()
        if server is not None:
            import asyncio
            from mcp.server.sse import run_sse_server

            asyncio.run(run_sse_server(server, host=host, port=port))
        else:
            self._run_sse_fallback(host=host, port=port)

    def _run_sse_fallback(self, host: str = "0.0.0.0", port: int = 8080) -> None:
        """Fallback SSE server when `mcp` package is not installed.

        Provides a simple HTTP server with JSON-RPC endpoints that
        mimic the MCP SSE protocol for basic compatibility.
        """
        import asyncio
        from http.server import HTTPServer, BaseHTTPRequestHandler

        mcp_self = self

        class SSEHandler(BaseHTTPRequestHandler):
            def _send_json(self, code: int, data: dict | list) -> None:
                body = json.dumps(data, default=str).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/tools/list":
                    self._send_json(200, {"tools": mcp_self.list_tools()})
                elif self.path == "/sse":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    # Send keepalive
                    self.wfile.write(b"data: {\"status\":\"ready\"}\\n\\n")
                    self.wfile.flush()
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length).decode() if content_length else "{}"
                try:
                    msg = json.loads(body)
                    method = msg.get("method", "")
                    params = msg.get("params", {})

                    if method == "tools/list":
                        self._send_json(200, {"tools": mcp_self.list_tools()})
                    elif method == "tools/call":
                        name = params.get("name")
                        args = params.get("arguments", {})
                        result = asyncio.run(mcp_self._handlers[name](**args))
                        self._send_json(200, {"result": result})
                    else:
                        self._send_json(400, {"error": f"Unknown method: {method}"})
                except Exception as e:
                    self._send_json(500, {"error": str(e)})

            def do_OPTIONS(self) -> None:
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.end_headers()

            def log_message(self, fmt, *args) -> None:
                pass  # suppress default logging

        httpd = HTTPServer((host, port), SSEHandler)
        print(f"Axiom MCP SSE server (fallback) listening on {host}:{port}")
        httpd.serve_forever()

    def _run_stdio_fallback(self) -> None:
        """Fallback stdio loop when `mcp` package is not installed."""
        import sys
        import asyncio

        async def handle_line(line: str) -> str | None:
            try:
                msg = json.loads(line)
                if msg.get("method") == "tools/list":
                    return json.dumps({"tools": self.list_tools()})
                elif msg.get("method") == "tools/call":
                    name = msg["params"]["name"]
                    args = msg["params"].get("arguments", {})
                    result = await self._handlers[name](**args)
                    return json.dumps({"result": result}, default=str)
                elif msg.get("method") == "shutdown":
                    return None
                else:
                    return json.dumps({"error": f"Unknown method: {msg.get('method')}"})
            except Exception as e:
                return json.dumps({"error": str(e)})

        async def main() -> None:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                response = await handle_line(line)
                if response is None:
                    break
                print(response, flush=True)

        asyncio.run(main())

    def _get_input_schema(self, name: str) -> dict:
        """Get JSON schema for a tool's input parameters."""
        schemas = {
            "create_campaign": {
                "type": "object",
                "properties": {
                    "config": {
                        "type": "object",
                        "description": "CampaignConfig dict",
                    }
                },
                "required": ["config"],
            },
            "list_campaigns": {"type": "object", "properties": {}},
            "get_campaign": {
                "type": "object",
                "properties": {"campaign_id": {"type": "string"}},
                "required": ["campaign_id"],
            },
            "delete_campaign": {
                "type": "object",
                "properties": {"campaign_id": {"type": "string"}},
                "required": ["campaign_id"],
            },
            "recommend": {
                "type": "object",
                "properties": {
                    "campaign_id": {"type": "string"},
                    "batch_size": {"type": "integer", "default": 1},
                },
                "required": ["campaign_id"],
            },
            "add_measurements": {
                "type": "object",
                "properties": {
                    "campaign_id": {"type": "string"},
                    "measurements": {
                        "type": "array",
                        "items": {"type": "object"},
                    },
                },
                "required": ["campaign_id", "measurements"],
            },
            "clear_measurements": {
                "type": "object",
                "properties": {"campaign_id": {"type": "string"}},
                "required": ["campaign_id"],
            },
            "get_summary": {
                "type": "object",
                "properties": {"campaign_id": {"type": "string"}},
                "required": ["campaign_id"],
            },
            "save_campaign": {
                "type": "object",
                "properties": {
                    "campaign_id": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["campaign_id", "path"],
            },
            "load_campaign": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            "maximize": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "parameters": {"type": "array", "items": {"type": "object"}},
                    "target_name": {"type": "string", "default": "objective"},
                    "seed": {"type": "integer"},
                },
                "required": ["name", "parameters"],
            },
            "minimize": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "parameters": {"type": "array", "items": {"type": "object"}},
                    "target_name": {"type": "string", "default": "objective"},
                    "seed": {"type": "integer"},
                },
                "required": ["name", "parameters"],
            },
        }
        return schemas.get(name, {"type": "object", "properties": {}})
