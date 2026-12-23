# Chapter 5: tool usage, tool learning, and MCP

**Run:** `flyte run pipeline.py ch05_tools`  ·  locally `python -m ch05_tools.tools`

## The idea

Three experiments on one question set: arithmetic (big numbers), private data (an inventory database no model can know), today's date, and general knowledge that needs no tool.

1. **Tool usage**: every question with and without three tools (`calculator`, `inventory`, `today`). Does it call a tool when it needs one, and only then? Without one, does it admit it can't know, or guess?
2. **Tool learning**: the inventory tool in two versions, with the same function underneath: a cryptic one (`"inv lookup"`, errors `ERR 400`) and a documented one whose errors explain the fix. The questions name the city; the tool wants a code.
3. **The Model Context Protocol**: the same tools in [`mcp_server.py`](mcp_server.py), a FastMCP server started as a subprocess. TinyAgent connects as an MCP client, discovers the tools with `tools/list`, and calls them with `tools/call`; every protocol call is logged and drawn.

## What the report shows

- accuracy heatmap (kind of question x with/without tools) and how often it reached for a tool
- a warning card for every answer that needed a tool, didn't call one, and was wrong
- the two inventory schemas side by side and the cryptic tool's hardest trajectory
- an MCP **sequence diagram** of the real requests and responses

## Results

Qwen4-35B-A3B, 32 questions in four kinds, each asked twice per condition (run `rnx9tqhz7gv4wqdp6cjh`):

| question kind | no tools | with tools | called a tool |
|---|---|---|---|
| arithmetic | 75% | 100% | 100% |
| private data | 0% | 100% | 100% |
| today's date | 0% | 62% | 62% |
| general knowledge | 100% | 100% | 0% |

- **When to call is the hard part.** 6 of 48 tool-needing questions got no tool call and a confident wrong answer, all of them dates ("Today is Thursday, April 02, 2026"). Without the database it never made up a stock number; with a clock it sometimes did not check it.
- **Tool learning:** a cryptic tool ("inv lookup", errors just "ERR 400") worked first try 0% of the time and reached 38% accuracy after 2.4 failed calls per question; the documented version worked first try 100% of the time.
- **MCP:** the same tools from a subprocess scored 88% vs 91% in process, with a median tools/call round trip of 6.4 ms. The protocol moves the plumbing, not the decisions.
