"""A research-and-analysis agent on Qwen4, where every tool call is a Flyte task.

The loop is plain OpenAI tool calling against the vLLM app (vLLM's `qwen4` tool parser
turns the model's tool-call tokens into `tool_calls`). What Flyte adds:

  - each tool call is a child action: its own pod, inputs/outputs in the UI, retries
  - tool calls in one turn run concurrently (Qwen4 often asks for several searches at once)
  - model-written code runs in a separate sandbox image, never in the agent's pod
  - the report repaints live with the whole trajectory: thinking, calls, results, charts

Qwen4 is natively multimodal, so when `run_python` produces a chart the loop hands the
PNG back to the model as an image, and it can check its own plot before answering.

    flyte run agent.py research --question "How has the price of an NVIDIA H100 changed..."
    flyte run agent.py research_batch                # the demo questions, one after another
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

import flyte

import report as R
from config import MODEL, VLLM_URL, agent_env
from tools import TOOL_SCHEMAS, TOOLS

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

SYSTEM = """You are a careful research analyst. Use the tools to find real, current data \
on the web, then analyse it with Python. Rules:
- Search before you assume. Prefer primary sources; fetch pages to read the actual numbers.
- When numbers matter, compute them with run_python rather than in your head.
- If you make a chart, look at the image you get back and fix anything wrong before answering.
- Long pages are cut at 12,000 characters: use fetch_page's `find` to jump to the part you
  need instead of fetching the same page again.
- Don't keep re-verifying a number you already have from a reliable source. Once you have
  enough data, stop searching and analyse.
- Cite the URLs you used. Say plainly when the data is uncertain or conflicting.
Finish with a concise answer (a few short paragraphs or a small table)."""

DEMO_QUESTIONS = [
    "Compare the populations of the five largest cities in Japan today with 1990. Which grew "
    "fastest? Make a chart.",
    "What were the last five years of global EV sales? Compute the year-over-year growth and "
    "plot it.",
    "Find the release dates and parameter counts of the open-weight Qwen models since Qwen2 and "
    "chart model size over time.",
]


def _assistant_message(msg) -> dict:
    """The assistant turn to send back. Thinking is kept (Qwen4 preserves thinking across
    tool calls by default), and tool calls are echoed so the results can refer to them."""
    out: dict = {"role": "assistant", "content": msg.content or ""}
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    if reasoning:
        out["reasoning_content"] = reasoning
    if msg.tool_calls:
        out["tool_calls"] = [{"id": tc.id, "type": "function", "function": {
            "name": tc.function.name, "arguments": tc.function.arguments}} for tc in msg.tool_calls]
    return out


async def _call_tool(name: str, raw_args: str) -> str:
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"arguments were not valid JSON: {e}"})
    fn = TOOLS.get(name)
    if fn is None:
        return json.dumps({"error": f"unknown tool {name!r}"})
    try:
        return await fn(**args)
    except Exception as e:  # noqa: BLE001 - the model should see the failure and adapt
        return json.dumps({"error": f"{type(e).__name__}: {e}"[:2000]})


VERIFY = """Before this counts as your final answer, fact-check it. For every number in your \
answer, find the exact passage in the pages you fetched that states it, and check it is for \
the right place, the right year and the right unit (a figure from a different census year is \
the classic mistake). Use fetch_page with `find` to look again if you need to. Then reply with \
a short "Checked:" list (figure, source passage), and the corrected final answer if anything \
was wrong, or the same answer if nothing was."""


@agent_env.task(report=True)
async def research(question: str, reasoning_effort: str = "high", max_turns: int = 24,
                   verify: bool = True) -> str:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=f"{VLLM_URL}/v1", api_key="none", timeout=1800)
    messages: list[dict] = [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": question}]
    trace: list[str] = []  # report cards, in order
    stats = {"turns": 0, "tool_calls": 0, "completion_tokens": 0, "images_seen": 0}
    R.set_live_title(f"<h2>Qwen4 research agent</h2>")
    t0 = time.time()

    def paint(status: str) -> None:
        head = R.intro(f"<b>Question:</b> {R.esc(question)}<br><span style='color:#898781'>"
                       f"{status} · turn {stats['turns']} · {stats['tool_calls']} tool calls · "
                       f"{stats['completion_tokens']} tokens · {time.time() - t0:.0f}s · "
                       f"reasoning_effort={reasoning_effort}</span>")
        R.live(head, *trace)

    final = ""
    for turn in range(max_turns):
        stats["turns"] = turn + 1
        left = max_turns - turn
        if left in (4, 1):
            # A budget, said out loud: research loops end in an answer, not a timeout.
            messages.append({"role": "user", "content": (
                f"You have {left} turn(s) left. Stop searching: compute with what you have, "
                f"make the chart, and give your final answer now." if left == 4 else
                "This is your last turn. Give the final answer now, without tools.")})
        paint("thinking…")
        resp = await client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOL_SCHEMAS, max_tokens=16384,
            tool_choice="none" if left == 1 else "auto",
            temperature=1.0, top_p=0.95,
            extra_body={"top_k": 20, "chat_template_kwargs": {"reasoning_effort": reasoning_effort}},
        )
        msg = resp.choices[0].message
        stats["completion_tokens"] += resp.usage.completion_tokens if resp.usage else 0
        messages.append(_assistant_message(msg))
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        if reasoning:
            trace.append(R.details(f"🧠 turn {turn + 1}: thinking ({len(reasoning)} chars)",
                                   R.text(reasoning)))
        if not msg.tool_calls:
            final = msg.content or ""
            if verify and not stats.get("verified") and max_turns - turn > 2:
                # Self-verification: one more pass over its own numbers before it may stop.
                stats["verified"] = True
                stats["draft_answer"] = final
                trace.append(R.h3("Draft answer") + R.intro(R.esc(final).replace("\n", "<br>")))
                trace.append(R.warn("🔎 Fact-check pass: the model re-checks every figure "
                                    "against the pages it fetched before the answer counts."))
                messages.append({"role": "user", "content": VERIFY})
                continue
            break

        calls = msg.tool_calls
        stats["tool_calls"] += len(calls)
        for tc in calls:
            trace.append(R.chat_card(f"{tc.function.name}({tc.function.arguments[:1500]})", "…",
                                     title=f"🔧 turn {turn + 1}"))
        paint(f"running {len(calls)} tool call(s)…")
        results = await asyncio.gather(*(_call_tool(tc.function.name, tc.function.arguments)
                                         for tc in calls))
        trace = trace[:len(trace) - len(calls)]

        images: list[str] = []
        for tc, result in zip(calls, results):
            shown = result
            if tc.function.name == "run_python":
                try:
                    r = json.loads(result)
                    images += r.pop("images", []) or []
                    shown = json.dumps(r)
                except json.JSONDecodeError:
                    pass
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": shown})
            trace.append(R.chat_card(f"{tc.function.name}({tc.function.arguments[:1500]})",
                                     shown[:3000], title=f"🔧 turn {turn + 1}"))
        if images:
            # The vision loop: show the model the chart(s) its own code just drew.
            stats["images_seen"] += len(images)
            messages.append({"role": "user", "content": [
                {"type": "text", "text": "Here are the figure(s) your code produced. Check them."},
                *[{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}"}}
                  for b in images]]})
            trace.append("".join(f'<img src="data:image/png;base64,{b}" style="max-width:640px;'
                                 f'border-radius:8px;margin:6px 0">' for b in images))
    else:
        final = "(stopped: hit max_turns before a final answer)"

    trace.append(R.h3("Final answer" if stats.get("verified") else "Answer")
                 + R.intro(R.esc(final).replace("\n", "<br>")))
    paint("done")
    stats.pop("draft_answer", None)
    return json.dumps({"question": question, "answer": final, **stats,
                       "seconds": round(time.time() - t0)})


@agent_env.task(report=True)
async def research_batch(questions: list[str] = DEMO_QUESTIONS,
                         reasoning_effort: str = "high") -> list[str]:
    """The demo questions, one after another; each is its own `research` action."""
    out = []
    for q in questions:
        out.append(await research(q, reasoning_effort))
    rows = [[R.esc(json.loads(o)["question"][:80]), json.loads(o)["turns"],
             json.loads(o)["tool_calls"], json.loads(o)["images_seen"],
             json.loads(o)["seconds"]] for o in out]
    R.set_live_title("<h2>Qwen4 research agent: batch</h2>")
    R.live(R.table(["question", "turns", "tool calls", "charts seen", "seconds"], rows))
    return out


if __name__ == "__main__":
    flyte.init_from_config()
    run = flyte.run(research, question=DEMO_QUESTIONS[0])
    print(run.url)
