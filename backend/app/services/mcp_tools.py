"""
MCP 工具管理 — 用 langchain-mcp-adapters 连接 MCP server，获取 LangChain BaseTool 列表
"""

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import StdioConnection
from app.config import get_settings

_client: MultiServerMCPClient | None = None
_tools: list | None = None


async def get_amap_tools() -> list:
    """获取高德地图 MCP 工具列表（单例，全局复用同一个 MCP 连接）"""
    global _client, _tools

    if _tools is not None:
        return _tools

    settings = get_settings()

    connection: StdioConnection = {
        "transport": "stdio",
        "command": "uvx",
        "args": ["amap-mcp-server"],
        "env": {"AMAP_MAPS_API_KEY": settings.amap_api_key},
    }
    _client = MultiServerMCPClient({"amap": connection})
    _tools = await _client.get_tools()
    print(f"✅ MCP 工具加载完成，共 {len(_tools)} 个工具")
    for t in _tools:
        print(f"   - {t.name}: {t.description[:50]}...")
    return _tools
