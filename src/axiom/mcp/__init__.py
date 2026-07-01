"""MCP server for axiom BO engine.

Exposes campaign management tools via the Model Context Protocol,
allowing AI assistants to create and manage BO campaigns.
"""

from axiom.mcp.server import AxiomMCPServer

__all__ = ["AxiomMCPServer"]
