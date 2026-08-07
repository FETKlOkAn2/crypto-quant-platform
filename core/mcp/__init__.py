"""
core/mcp -- Model Context Protocol server for the trading platform.

Exposes the platform's research-and-execution surface (strategy registry,
backtests, walk-forward, paper trading) as MCP tools so any MCP client
(Claude Desktop, Cursor, custom agents) can drive it conversationally.

Run with:
    python -m core.mcp.server

See core/mcp/README.md for client wiring (e.g. Claude Desktop config).
"""

from core.mcp.server import build_server, mcp  # noqa: F401
