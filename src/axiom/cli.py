"""Command-line interface for axiom BO engine.

Commands:
  axiom serve       Start the REST API server
  axiom mcp         Start the MCP server (stdio or SSE)
  axiom campaign    Campaign management utilities
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="axiom",
        description="Axiom BO Engine — modular Bayesian Design of Experiments",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ── axiom serve ────────────────────────────────────────────────

    serve_parser = subparsers.add_parser("serve", help="Start the REST API server")
    serve_parser.add_argument(
        "--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)"
    )
    serve_parser.add_argument(
        "--port", type=int, default=8000, help="Port (default: 8000)"
    )
    serve_parser.add_argument(
        "--store",
        choices=["memory", "disk"],
        default="memory",
        help="Store type (default: memory)",
    )
    serve_parser.add_argument(
        "--store-dir",
        type=str,
        default="./axiom_data",
        help="Directory for disk store (default: ./axiom_data)",
    )
    serve_parser.add_argument(
        "--cors-origins",
        nargs="*",
        default=None,
        help="Allowed CORS origins (default: all)",
    )

    # ── axiom mcp ──────────────────────────────────────────────────

    mcp_parser = subparsers.add_parser("mcp", help="Start the MCP server")
    mcp_parser.add_argument(
        "--transport",
        choices=["stdio", "sse"],
        default="stdio",
        help="Transport type (default: stdio)",
    )
    mcp_parser.add_argument(
        "--host", default="0.0.0.0", help="SSE bind address (default: 0.0.0.0)"
    )
    mcp_parser.add_argument(
        "--port", type=int, default=8080, help="SSE port (default: 8080)"
    )
    mcp_parser.add_argument(
        "--store",
        choices=["memory", "disk"],
        default="memory",
        help="Store type (default: memory)",
    )
    mcp_parser.add_argument(
        "--store-dir",
        type=str,
        default="./axiom_data",
        help="Directory for disk store (default: ./axiom_data)",
    )

    # ── axiom campaign ─────────────────────────────────────────────

    campaign_parser = subparsers.add_parser("campaign", help="Campaign management utilities")
    campaign_sub = campaign_parser.add_subparsers(dest="campaign_command")

    # axiom campaign list
    list_parser = campaign_sub.add_parser("list", help="List campaigns from a disk store")
    list_parser.add_argument(
        "--store-dir", type=str, default="./axiom_data", help="Store directory"
    )

    # axiom campaign info
    info_parser = campaign_sub.add_parser("info", help="Show campaign details")
    info_parser.add_argument("campaign_id", help="Campaign ID")
    info_parser.add_argument(
        "--store-dir", type=str, default="./axiom_data", help="Store directory"
    )

    # axiom campaign delete
    delete_parser = campaign_sub.add_parser("delete", help="Delete a campaign")
    delete_parser.add_argument("campaign_id", help="Campaign ID")
    delete_parser.add_argument(
        "--store-dir", type=str, default="./axiom_data", help="Store directory"
    )

    # axiom campaign create
    create_parser = campaign_sub.add_parser("create", help="Create a campaign from a config JSON file")
    create_parser.add_argument("config_path", help="Path to campaign config JSON file")
    create_parser.add_argument(
        "--store-dir", type=str, default="./axiom_data", help="Store directory"
    )

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "serve":
        return _cmd_serve(args)
    elif args.command == "mcp":
        return _cmd_mcp(args)
    elif args.command == "campaign":
        return _cmd_campaign(args)

    return 0


def _make_store(args):
    """Create a store based on CLI args."""
    if getattr(args, "store", "memory") == "disk":
        from axiom.store.disk import DiskStore
        return DiskStore(args.store_dir)
    else:
        from axiom.store.memory import InMemoryStore
        return InMemoryStore()


def _cmd_serve(args) -> int:
    """Start the REST API server."""
    import uvicorn

    store = _make_store(args)
    cors_origins = args.cors_origins if args.cors_origins else None

    from axiom.api.app import create_app

    app = create_app(store=store, cors_origins=cors_origins)

    print(f"Starting Axiom API server on {args.host}:{args.port}")
    print(f"Store: {args.store}" + (f" ({args.store_dir})" if args.store == "disk" else ""))

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_mcp(args) -> int:
    """Start the MCP server."""
    store = _make_store(args)

    from axiom.mcp.server import AxiomMCPServer

    server = AxiomMCPServer(store=store)

    if args.transport == "stdio":
        server.run_stdio()
    else:
        print(f"Starting Axiom MCP SSE server on {args.host}:{args.port}")
        server.run_sse(host=args.host, port=args.port)

    return 0


def _cmd_campaign(args) -> int:
    """Campaign management utilities."""
    if args.campaign_command is None:
        print("Usage: axiom campaign <list|info|delete|create> [options]")
        return 1

    import asyncio
    from axiom.store.disk import DiskStore

    store = DiskStore(args.store_dir)

    if args.campaign_command == "list":
        summaries = asyncio.run(store.list())
        if not summaries:
            print("No campaigns found.")
            return 0
        print(f"{'ID':<40} {'Name':<20} {'Iter':<6} {'Meas':<6} {'Best':<10}")
        print("-" * 86)
        for s in summaries:
            best = f"{s.best_value:.4f}" if s.best_value is not None else "N/A"
            print(f"{s.id:<40} {s.name:<20} {s.iteration:<6} {s.n_measurements:<6} {best:<10}")
        return 0

    elif args.campaign_command == "info":
        try:
            state = asyncio.run(store.get(args.campaign_id))
        except KeyError:
            print(f"Campaign '{args.campaign_id}' not found.")
            return 1
        print(f"ID:          {state.id}")
        print(f"Name:        {state.config.name}")
        print(f"Iteration:   {state.iteration}")
        print(f"Measurements: {len(state.measurements)}")
        print(f"Pending:     {len(state.pending)}")
        print(f"Best value:  {state.best_value}")
        print(f"Best params: {state.best_params}")
        print(f"Created:     {state.created_at}")
        print(f"Updated:     {state.updated_at}")
        if state.config.metadata:
            print(f"Metadata:    {state.config.metadata}")
        return 0

    elif args.campaign_command == "delete":
        try:
            asyncio.run(store.delete(args.campaign_id))
            print(f"Deleted campaign '{args.campaign_id}'.")
        except KeyError:
            print(f"Campaign '{args.campaign_id}' not found.")
            return 1
        return 0

    elif args.campaign_command == "create":
        import json
        from axiom.models.campaign import CampaignConfig

        with open(args.config_path) as f:
            config_dict = json.load(f)
        config = CampaignConfig.model_validate(config_dict)
        campaign_id = asyncio.run(store.create(config))
        print(f"Created campaign '{campaign_id}' ({config.name}).")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
