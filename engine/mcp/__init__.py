"""Model Context Protocol (MCP) server package for MeetingCore."""

from engine.mcp.server import MeetingCoreMcpService, create_mcp_server

__all__ = ["MeetingCoreMcpService", "create_mcp_server"]
