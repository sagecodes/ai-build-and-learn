"""Chapter 5: tool usage, tool learning, and the Model Context Protocol.

Three experiments on one question set (arithmetic, a private inventory database, today's
date, and general knowledge that needs no tool):

  1. tool usage     with tools vs without: does the agent call a tool when (and only when) it
                    needs one, and what does it do without one: say it can't know, or guess?
  2. tool learning  the inventory tool with a cryptic description and terse errors vs a good
                    description and helpful errors: how many tries until the call works?
  3. MCP            the same tools served by an MCP server in a subprocess; TinyAgent
                    discovers them with tools/list and calls them with tools/call

    python -m ch05_tools.tools
    flyte run pipeline.py ch05_tools
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

import report as R
from brain import Brain
from ch05_tools import mcp_server as _bundle_server  # noqa: F401 - imported so `flyte run` ships it
from ch05_tools import toolbox as T
from tinyagent import TinyAgent, Tool, gather_limited, tool

SYSTEM = "You are a helpful assistant for an office-furniture company. Answer briefly."
DATE = "today's date"
KINDS = ["arithmetic", "private data", DATE, "general knowledge"]
KIND_COLORS = {"arithmetic": R.BLUE, "private data": R.ORANGE, "today's date": R.AQUA, "general knowledge": R.VIOLET}
NEEDS_TOOL = {"arithmetic": True, "private data": True, "today's date": True, "general knowledge": False}


def local_tools(helpful: bool = True) -> list[Tool]:
    @tool
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression exactly (numbers and + - * / ** % // only).

        Args:
            expression: e.g. "48213 * 9071 - 5"
        """
        return T.calculate(expression)

    if helpful:
        @tool
        def inventory(sku: str, warehouse: str) -> str:
            """Units in stock for one product in one warehouse.

            Args:
                sku: product code like 'SKU-4471'
                warehouse: warehouse code: LIS (Lisbon), OPO (Porto) or OSL (Oslo)
            """
            return T.lookup(sku, warehouse, helpful=True)
    else:
        @tool(name="inventory", description="inv lookup")
        def inventory(sku: str, warehouse: str) -> str:
            return T.lookup(sku, warehouse, helpful=False)

    @tool
    def today() -> str:
        """Today's date and weekday."""
        return T.today()

    return [calculator, inventory, today]


def grade(q: dict, answer: str) -> bool:
    a = answer.lower().replace(",", "")
    return any(k.lower().replace(",", "") in a for k in q["keys"])


ABSTAIN = ("don't have", "do not have", "can't", "cannot", "unable", "no access", "not able", "don't know",
           "do not know", "not sure", "real-time", "check your", "i'm not")


async def ask(brain: Brain, q: dict, tools: list[Tool] | None, max_turns: int = 6) -> dict:
    agent = TinyAgent(brain, tools or [], SYSTEM, max_turns=max_turns, temperature=0.0)
    traj = await agent.run(q["q"])
    calls = [s for s in traj.steps if s.kind == "act"]
    errors = [s for s in traj.steps if s.kind == "observe" and (s.text.startswith("error") or s.text.startswith("ERR"))]
    return {**q, "answer": traj.answer, "correct": grade(q, traj.answer), "calls": len(calls),
            "tools_used": [c.tool for c in calls], "errors": len(errors), "turns": traj.turns,
            "abstained": any(w in traj.answer.lower() for w in ABSTAIN), "traj": json.loads(traj.to_json())}


# ── MCP: TinyAgent as an MCP client ─────────────────────────────────────────────

class MCPTools:
    """Connect to an MCP server over stdio, turn its tools into TinyAgent tools, and keep a log
    of every protocol call (method, params, how long it took) for the sequence diagram."""

    def __init__(self):
        self.log: list[dict] = []
        self.t0 = time.time()

    def _note(self, method: str, params: dict, result: str, t: float):
        self.log.append({"method": method, "params": params, "result": result[:300],
                         "start": t - self.t0, "ms": (time.time() - t) * 1000})

    async def __aenter__(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        root = Path(__file__).resolve().parent.parent
        params = StdioServerParameters(command=sys.executable, args=["-m", "ch05_tools.mcp_server"], cwd=str(root),
                                       env={**os.environ, "PYTHONPATH": str(root)})
        self._cm = stdio_client(params)
        read, write = await self._cm.__aenter__()
        self._sess_cm = ClientSession(read, write)
        self.session = await self._sess_cm.__aenter__()
        t = time.time()
        info = await self.session.initialize()
        self._note("initialize", {"clientInfo": "TinyAgent"}, f"server {info.serverInfo.name} "
                   f"v{info.serverInfo.version}, protocol {info.protocolVersion}", t)
        t = time.time()
        listed = await self.session.list_tools()
        self._note("tools/list", {}, ", ".join(x.name for x in listed.tools), t)
        self.tools = [self._wrap(x) for x in listed.tools]
        self.schemas = [x.model_dump() for x in listed.tools]
        return self

    def _wrap(self, spec) -> Tool:
        async def call(**kwargs):
            t = time.time()
            res = await self.session.call_tool(spec.name, kwargs)
            text = "".join(getattr(c, "text", "") for c in res.content)
            self._note("tools/call", {"name": spec.name, "arguments": kwargs}, text, t)
            return text
        return Tool(spec.name, spec.description or "", spec.inputSchema, call)

    async def __aexit__(self, *exc):
        await self._sess_cm.__aexit__(*exc)
        await self._cm.__aexit__(*exc)


def sequence_diagram(log: list[dict], limit: int = 12) -> str:
    """The MCP conversation as a sequence diagram: TinyAgent on the left, the server on the right."""
    rows = log[:limit]
    h = 60 + 52 * len(rows)
    g = [f'<svg width="760" height="{h}" viewBox="0 0 760 {h}" style="max-width:100%;background:{R.SURFACE};border-radius:6px">',
         f'<text x="120" y="26" fill="{R.INK}" font-size="14" text-anchor="middle">TinyAgent (MCP client)</text>',
         f'<text x="640" y="26" fill="{R.INK}" font-size="14" text-anchor="middle">warehouse-tools (MCP server)</text>',
         f'<line x1="120" y1="36" x2="120" y2="{h - 10}" stroke="{R.AXIS}" stroke-dasharray="4 4"/>',
         f'<line x1="640" y1="36" x2="640" y2="{h - 10}" stroke="{R.AXIS}" stroke-dasharray="4 4"/>']
    for i, e in enumerate(rows):
        y = 56 + 52 * i
        req = e["method"] + ("  " + json.dumps(e["params"].get("arguments", e["params"]))[:60] if e["params"] else "")
        g.append(f'<line x1="124" y1="{y}" x2="634" y2="{y}" stroke="{R.ORANGE}" marker-end="url(#ar)"/>'
                 f'<text x="380" y="{y - 5}" fill="{R.ORANGE}" font-size="11.5" text-anchor="middle" '
                 f'font-family="ui-monospace,monospace">{R.esc(req)}</text>')
        g.append(f'<line x1="636" y1="{y + 20}" x2="126" y2="{y + 20}" stroke="{R.AQUA}" marker-end="url(#ar2)"/>'
                 f'<text x="380" y="{y + 33}" fill="{R.AQUA}" font-size="11" text-anchor="middle">'
                 f'{R.esc(e["result"][:80])} · {e["ms"]:.0f} ms</text>')
    g.append(f'<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
             f'<path d="M0,0 L8,4 L0,8 z" fill="{R.ORANGE}"/></marker><marker id="ar2" markerWidth="8" markerHeight="8" '
             f'refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="{R.AQUA}"/></marker></defs></svg>')
    return "".join(g)


async def main(argv: list[str] | None = None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2, help="times each question is asked per condition")
    a = ap.parse_args(argv or [])
    brain = Brain(concurrency=24)
    qs = T.questions() * a.repeats
    head = [R.intro(
        "A tool lets an LLM reach past its weights: exact arithmetic, data it was never trained on, the present "
        "day. The model never runs a tool itself; it writes a structured request (a name and JSON arguments), "
        f"the agent runs it, and the result goes back as text. {len(T.questions())} questions in four kinds, each "
        f"asked {a.repeats}x per condition.")]
    R.live(*head, R.progress("experiment 1: with and without tools", 0.05))

    no_tools = await gather_limited([ask(brain, q, None) for q in qs], limit=24)
    with_tools = await gather_limited([ask(brain, q, local_tools()) for q in qs], limit=24)
    R.live(*head, R.progress("experiment 2: tool learning", 0.45))
    inv_qs = [q for q in qs if q["kind"] == "private data"]
    # ask the inventory questions by city name, so the model must translate to a warehouse code
    cryptic = await gather_limited([ask(brain, q, local_tools(helpful=False), max_turns=8) for q in inv_qs], limit=24)
    helpful = await gather_limited([ask(brain, q, local_tools(helpful=True), max_turns=8) for q in inv_qs], limit=24)
    R.live(*head, R.progress("experiment 3: the same tools over MCP", 0.7))
    async with MCPTools() as mcp_tools:
        over_mcp = []
        for q in T.questions():  # sequential: one stdio connection, and the log stays readable
            over_mcp.append(await ask(brain, q, mcp_tools.tools))
        mcp_log, mcp_schemas = mcp_tools.log, mcp_tools.schemas

    parts = list(head)

    # ── 1. tool usage
    parts.append(R.h3("1. Tool usage: when does it reach for a tool?"))
    acc = {(k, c): statistics.mean(r["correct"] for r in rs if r["kind"] == k)
           for c, rs in (("no tools", no_tools), ("with tools", with_tools)) for k in KINDS}
    call_rate = {k: statistics.mean(r["calls"] > 0 for r in with_tools if r["kind"] == k) for k in KINDS}
    n_k = len([q for q in qs if q["kind"] == KINDS[0]])
    parts.append(R.row(
        R.heatmap(["no tools", "with tools"], KINDS, [[acc[k, c] for k in KINDS] for c in ("no tools", "with tools")],
                  title=f"accuracy ({n_k} questions per cell)"),
        R.bars([(k, call_rate[k]) for k in KINDS], "share of questions where it called a tool", fmt="{:.0%}",
               colors=[KIND_COLORS[k] for k in KINDS], width=440)))
    private_nt = [r for r in no_tools if r["kind"] == "private data"]
    abst = statistics.mean(r["abstained"] for r in private_nt)
    guessed = [r for r in private_nt if not r["abstained"]]
    se = R.se_prop(0.5, n_k)
    parts.append(R.explain(
        how="Left: right answers per kind of question, without and with the three tools. Right: how often it "
            "called any tool. General-knowledge questions need no tool, so a good agent should mostly leave them alone.",
        notice=f"Arithmetic went from {R.pct(acc['arithmetic', 'no tools'])} to {R.pct(acc['arithmetic', 'with tools'])} with a "
               f"calculator; private data from {R.pct(acc['private data', 'no tools'])} to {R.pct(acc['private data', 'with tools'])}; "
               f"today's date from {R.pct(acc[DATE, 'no tools'])} to {R.pct(acc[DATE, 'with tools'])}. It called a tool on "
               f"{R.pct(call_rate['general knowledge'])} of general-knowledge questions, where none is needed. Without "
               f"the database, it said it couldn't know the stock level {R.pct(abst)} of the time"
               + (f", and made up a number the other {len(guessed)} time(s)" if guessed else "") + "."))
    skipped = [r for r in with_tools if NEEDS_TOOL[r["kind"]] and r["calls"] == 0 and not r["correct"]]
    if skipped:
        by_kind = {k: sum(r["kind"] == k for r in skipped) for k in KINDS if any(r["kind"] == k for r in skipped)}
        eg = skipped[0]
        parts.append(R.warn(f"<b>Had the tool, didn't use it:</b> {len(skipped)} answer(s) needed a tool, got none, and "
                            f"were wrong ({', '.join(f'{k}: {v}' for k, v in by_kind.items())}). For example "
                            f"<i>{R.esc(eg['q'])}</i> → “{R.esc(eg['answer'][:160])}”. The model answered from its "
                            "weights with full confidence: deciding <i>when</i> a tool is needed is the hard part of "
                            "tool use, not calling it."))
    ex = next((r for r in with_tools if r["kind"] == "private data" and r["correct"]), None)
    nt = next((r for r in no_tools if r["kind"] == "arithmetic" and not r["correct"]), None)
    cards = []
    if nt:
        cards.append(R.chat_card(nt["q"], nt["answer"], meta=f"no tools · right answer {nt['keys'][0]} · ✗", width=470))
    if ex:
        from tinyagent import Trajectory
        cards.append('<div style="max-width:520px">' + R.trajectory(Trajectory.from_json(json.dumps(ex["traj"])),
                                                                    "with tools: a private-data question") + "</div>")
    parts.append(R.row(*cards))

    # ── 2. tool learning
    parts.append(R.h3("2. Tool learning: documentation and error messages"))
    def summ(rs):
        return {"acc": statistics.mean(r["correct"] for r in rs), "calls": statistics.mean(r["calls"] for r in rs),
                "errors": statistics.mean(r["errors"] for r in rs),
                "first": statistics.mean(r["calls"] > 0 and r["errors"] == 0 for r in rs)}
    sc, sh = summ(cryptic), summ(helpful)
    parts.append(R.row(
        R.table(["inventory tool", "right answer", "worked first try", "calls per question", "errors per question"],
                [["cryptic: 'inv lookup', errors 'ERR 400'", R.pct(sc["acc"]), R.pct(sc["first"]), f"{sc['calls']:.1f}", f"{sc['errors']:.1f}"],
                 ["documented, errors explain the fix", R.pct(sh["acc"]), R.pct(sh["first"]), f"{sh['calls']:.1f}", f"{sh['errors']:.1f}"]],
                caption=f"{len(inv_qs)} inventory questions each; the questions name the city, the tool wants a code"),
        # Side by side: the difference IS the lesson, so put the two where the eye can diff them.
        R.row(R.text("cryptic schema:\n" + json.dumps(local_tools(False)[1].schema()["function"], indent=1)),
              R.text("documented schema:\n" + json.dumps(local_tools(True)[1].schema()["function"], indent=1)))))
    worst = max(cryptic, key=lambda r: r["errors"])
    from tinyagent import Trajectory
    parts.append(R.trajectory(Trajectory.from_json(json.dumps(worst["traj"])),
                              f"the cryptic tool's hardest question ({worst['errors']} errors before {'getting it' if worst['correct'] else 'giving up'})",
                              open_=False))
    parts.append(R.explain(notice=f"With the cryptic tool, {R.pct(sc['first'])} of calls worked first time and it made "
                                  f"{sc['errors']:.1f} failed calls per question; documented, {R.pct(sh['first'])} and "
                                  f"{sh['errors']:.1f}. Final accuracy: {R.pct(sc['acc'])} vs {R.pct(sh['acc'])}. "
                                  "The model learns how to use a tool in context, from its description and from its "
                                  "errors: a tool's docs and error messages are part of the prompt."))

    # ── 3. MCP
    parts.append(R.h3("3. The Model Context Protocol"))
    acc_mcp = statistics.mean(r["correct"] for r in over_mcp)
    acc_loc = statistics.mean(r["correct"] for r in with_tools)
    call_ms = [e["ms"] for e in mcp_log if e["method"] == "tools/call"]
    parts.append(R.explain(
        how="The same three tools, now in a separate process that speaks MCP (JSON-RPC over stdio). TinyAgent did "
            "not import them: it asked the server what it offers (tools/list), turned the answer into tool schemas, "
            "and called them through tools/call. Below, the start of that conversation."))
    parts.append(sequence_diagram(mcp_log))
    parts.append(R.row(
        R.tiles([("questions answered right", R.pct(acc_mcp), f"in-process tools: {R.pct(acc_loc)}"),
                 ("tool calls over MCP", str(len(call_ms)), "tools/call requests"),
                 ("median tools/call", f"{statistics.median(call_ms):.1f} ms" if call_ms else "n/a", "round trip to the server")]),
        R.details("What tools/list returned", R.text(json.dumps(mcp_schemas, indent=1)[:3000]))))
    parts.append(R.explain(notice="Nothing about the agent changed: MCP only moved the tools behind a standard "
                                  "interface, so any MCP client (an IDE, a desktop assistant, another agent) can use "
                                  f"them, and this agent can use anyone's MCP server. Accuracy over MCP: {R.pct(acc_mcp)}; "
                                  f"with the same tools in-process: {R.pct(acc_loc)}."))

    parts.append(R.takeaways([
        "A tool call is text: the model writes a name and JSON arguments, the agent runs the code.",
        f"Tools turned guessing into knowing on arithmetic, private data and the date; on general knowledge the "
        f"model mostly answered from its weights (tool use {R.pct(call_rate['general knowledge'])}).",
        (f"Without the database it said it didn't know {R.pct(abst)} of the time; the rest were made-up numbers, "
         "which is why tool access matters most where the model cannot know." if guessed else
         "Without the database it said every time that it couldn't know the stock level: no made-up numbers. The "
         "failure mode it did show was subtler: answering from its weights when it had the tool and didn't use it."),
        f"It skipped a needed tool and answered wrong {len(skipped)} time(s) out of "
        f"{sum(NEEDS_TOOL[r['kind']] for r in with_tools)} tool-needing questions: knowing when to call is harder than calling.",
        f"Tool learning happens in context: documented tools with helpful errors worked first try {R.pct(sh['first'])} "
        f"of the time vs {R.pct(sc['first'])} for the cryptic version.",
        "MCP standardises the plumbing; it does not change what the model decides.",
    ]))
    parts.append(R.details("Brain usage", R.text(json.dumps(brain.usage(), indent=1))))
    return parts


if __name__ == "__main__":
    import pathlib
    out = asyncio.run(main(sys.argv[1:]))
    pathlib.Path("ch05_smoke.html").write_text(R.STYLE + "".join(out))
    print("wrote ch05_smoke.html")
