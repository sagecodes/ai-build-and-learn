"""The agent's tools. Each is a Flyte task, so every call the model makes runs as its own
action: visible in the UI with its inputs and outputs, retried on failure, and (for
`run_python`) isolated in a separate pod with its own image.

    web_search(query)  -> top results (title, url, snippet): Tavily if the project has a
                          TAVILY_API_KEY secret, else ddgs (open-source metasearch, no key)
    fetch_page(url)    -> the readable text of a page
    run_python(code)   -> stdout/stderr, plus every matplotlib figure as a PNG.
                          The agent loop shows those PNGs back to Qwen4, which is
                          natively multimodal, so the model can look at its own chart.
"""

from __future__ import annotations

import json
import logging

import flyte

from config import sandbox_env, tools_env

log = logging.getLogger(__name__)

MAX_PAGE_CHARS = 12_000
MAX_OUTPUT_CHARS = 6_000

# OpenAI-format tool schemas, passed to the model on every turn.
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Search the web. Returns the top results as title, url and snippet.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "the search query"},
            "max_results": {"type": "integer", "description": "1-10, default 5"},
        }, "required": ["query"]},
    }},
    {"type": "function", "function": {
        "name": "fetch_page",
        "description": (
            "Fetch a web page and return its main text, at most 12,000 characters per call. "
            "Long pages: pass `find` to get only the passages around a word or phrase (e.g. a "
            "year or a table heading), or `offset` to read further into the page."),
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string"},
            "find": {"type": "string", "description": "return only the text around matches of this"},
            "offset": {"type": "integer", "description": "start reading at this character"},
        }, "required": ["url"]},
    }},
    {"type": "function", "function": {
        "name": "run_python",
        "description": (
            "Run a self-contained Python 3.11 script in a fresh sandbox with numpy, pandas, "
            "matplotlib and httpx installed. Print what you want to see. Any matplotlib "
            "figures still open at the end are returned to you as images, so you can check "
            "a chart visually. Nothing persists between calls."),
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "the full script"},
        }, "required": ["code"]},
    }},
]


_NO_RESULTS = {"results": [], "hint": "No results. Use fewer, broader keywords: drop exact "
               "figures and quotes, and try English and the local language."}


# The search backends are @flyte.trace spans inside the web_search action: the UI shows
# which engine ran, its raw results and its latency, and both attempts when it falls back.
@flyte.trace
async def tavily_search(query: str, max_results: int) -> list[dict]:
    import os

    from tavily import AsyncTavilyClient

    r = await AsyncTavilyClient(api_key=os.environ["TAVILY_API_KEY"]).search(
        query=query, max_results=max_results, search_depth="basic")
    return [{"title": h.get("title"), "url": h.get("url"), "snippet": h.get("content")}
            for h in r.get("results", [])]


@flyte.trace
async def ddgs_search(query: str, max_results: int) -> list[dict]:
    import asyncio

    from ddgs import DDGS

    try:
        hits = await asyncio.to_thread(DDGS().text, query, max_results=max_results)
    except Exception as e:  # ddgs raises on an empty result page
        if "No results" not in str(e):
            raise
        return []
    return [{"title": h.get("title"), "url": h.get("href"), "snippet": h.get("body")} for h in hits]


@tools_env.task(retries=2)
async def web_search(query: str, max_results: int = 5) -> str:
    """Tavily first (when the project has the key), ddgs if it errors or finds nothing."""
    import os

    max_results = max(1, min(int(max_results), 10))
    out: list[dict] = []
    if os.environ.get("TAVILY_API_KEY"):
        try:
            out = await tavily_search(query, max_results)
        except Exception as e:  # quota, network: fall back rather than fail the turn
            log.warning(f"tavily failed, falling back to ddgs: {e!r}")
    if not out:
        out = await ddgs_search(query, max_results)
    log.info(f"web_search({query!r}) -> {len(out)} results")
    return json.dumps(out, indent=1) if out else json.dumps(_NO_RESULTS)


@tools_env.task(retries=1)
async def fetch_page(url: str, find: str = "", offset: int = 0) -> str:
    import httpx
    import trafilatura

    async with httpx.AsyncClient(timeout=30, follow_redirects=True,
                                 headers={"User-Agent": "Mozilla/5.0 (qwen4-agent demo)"}) as c:
        r = await c.get(url)
    if "html" not in r.headers.get("content-type", "html"):
        text = r.text  # CSV, JSON, plain text: return as-is
    else:
        text = trafilatura.extract(r.text, include_tables=True, include_links=False) or ""
    text = text.strip() or f"(no readable text; HTTP {r.status_code})"
    total = len(text)
    if find:
        # Windows around each match, merged, so a table deep in a long page is reachable.
        low, key, spans = text.lower(), find.lower(), []
        i = low.find(key)
        while i >= 0 and len(spans) < 12:
            a, b = max(0, i - 1500), min(total, i + 2500)
            if spans and a <= spans[-1][1]:
                spans[-1] = (spans[-1][0], b)
            else:
                spans.append((a, b))
            i = low.find(key, i + 1)
        if not spans:
            return f"(no match for {find!r} in {total} chars; try another word, or `offset`)"
        text = "\n...\n".join(f"[chars {a}-{b}] " + text[a:b] for a, b in spans)
        return text[:MAX_PAGE_CHARS]
    text = text[offset:]
    if len(text) > MAX_PAGE_CHARS:
        nxt = offset + MAX_PAGE_CHARS
        text = (text[:MAX_PAGE_CHARS] + f"\n...[truncated: page has {total} chars. Read on with "
                f"offset={nxt}, or use `find` to jump to a word]")
    return text


# Runs inside the sandbox: exec the model's code, then save every open figure.
_HARNESS = r'''
import base64, io, json, sys, traceback
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
code = open(sys.argv[1]).read()
error = None
try:
    exec(compile(code, "agent_code.py", "exec"), {"__name__": "__main__"})
except BaseException:
    error = traceback.format_exc(limit=4)
images = []
for num in plt.get_fignums()[:4]:
    buf = io.BytesIO()
    plt.figure(num).savefig(buf, format="png", dpi=90, bbox_inches="tight")
    images.append(base64.b64encode(buf.getvalue()).decode())
print("\n@@RESULT@@" + json.dumps({"error": error, "images": images}))
'''


@sandbox_env.task(retries=0)
async def run_python(code: str, timeout_s: int = 120) -> str:
    """Execute model-written code in this pod. Returns JSON: stdout, error, images."""
    import asyncio
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as h:
        h.write(_HARNESS)
    proc = await asyncio.create_subprocess_exec(
        "python", h.name, f.name, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    try:
        raw, _ = await asyncio.wait_for(proc.communicate(), timeout_s)
    except asyncio.TimeoutError:
        proc.kill()
        return json.dumps({"stdout": "", "error": f"timed out after {timeout_s}s", "images": []})
    text = raw.decode(errors="replace")
    stdout, _, tail = text.partition("\n@@RESULT@@")
    result = json.loads(tail) if tail else {"error": "sandbox crashed", "images": []}
    if len(stdout) > MAX_OUTPUT_CHARS:
        stdout = stdout[:MAX_OUTPUT_CHARS] + f"\n...[truncated, {len(stdout)} chars]"
    return json.dumps({"stdout": stdout, **result})


TOOLS = {"web_search": web_search, "fetch_page": fetch_page, "run_python": run_python}
