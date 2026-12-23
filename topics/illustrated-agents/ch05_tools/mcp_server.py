"""The chapter 5 tools as a Model Context Protocol server.

Same three functions as toolbox.py, but published over MCP (JSON-RPC on stdio), so any MCP
client can discover and call them without knowing they are Python:

    python -m ch05_tools.mcp_server        # speaks MCP on stdin/stdout
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from ch05_tools import toolbox

mcp = FastMCP("warehouse-tools")


@mcp.tool()
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression exactly (numbers and + - * / ** % // only)."""
    return toolbox.calculate(expression)


@mcp.tool()
def inventory(sku: str, warehouse: str) -> str:
    """Units in stock for a product in one warehouse. sku looks like 'SKU-4471'; warehouse is a
    code: LIS (Lisbon), OPO (Porto) or OSL (Oslo)."""
    return toolbox.lookup(sku, warehouse, helpful=True)


@mcp.tool()
def today() -> str:
    """Today's date and weekday."""
    return toolbox.today()


if __name__ == "__main__":
    mcp.run()
