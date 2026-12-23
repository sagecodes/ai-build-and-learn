"""TinyAgent: the whole agent loop, small enough to read in one sitting.

    perceive -> decide -> act -> perceive the result -> ...

  - perceive: the conversation so far (the task, every tool result) is the agent's input
  - decide:   the LLM reads it and writes either a final answer or one or more tool calls
  - act:      each tool call runs a plain Python function; its return value is the next
              observation

A tool is any Python function with type hints and a docstring; `tool()` turns it into the
JSON schema the model sees. Every step is recorded as a `Step` so the reports can replay
the run: what the agent saw, what it thought, what it did, what came back.

Later chapters bolt things onto this same loop: memory (ch4), MCP tools (ch5), a planner
and reflection (ch6), sub-agents (ch8), eyes (ch9), a code sandbox (ch10).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
import typing
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable

from brain import Brain, Reply

_JSON_TYPES = {int: "integer", float: "number", str: "string", bool: "boolean", list: "array", dict: "object"}


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., Any]

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}

    async def __call__(self, **kwargs) -> str:
        out = self.fn(**kwargs)
        if inspect.isawaitable(out):
            out = await out
        return out if isinstance(out, str) else json.dumps(out)


def tool(fn: Callable | None = None, *, name: str | None = None, description: str | None = None):
    """Decorator: a typed, documented function becomes a tool. Argument descriptions come
    from `name: text` lines in the docstring's Args section."""
    def wrap(f: Callable) -> Tool:
        doc = inspect.getdoc(f) or ""
        summary = doc.split("\n\nArgs:")[0].strip()
        arg_docs = dict(re.findall(r"^\s*(\w+):\s*(.+)$", doc.split("Args:")[1], re.M)) if "Args:" in doc else {}
        hints = typing.get_type_hints(f)
        props, required = {}, []
        for p in inspect.signature(f).parameters.values():
            t = hints.get(p.name, str)
            origin = typing.get_origin(t)
            if origin is typing.Literal:
                spec = {"type": "string", "enum": list(typing.get_args(t))}
            else:
                spec = {"type": _JSON_TYPES.get(origin or t, "string")}
            if p.name in arg_docs:
                spec["description"] = arg_docs[p.name]
            props[p.name] = spec
            if p.default is inspect.Parameter.empty:
                required.append(p.name)
        return Tool(name or f.__name__, description or summary,
                    {"type": "object", "properties": props, "required": required}, f)
    return wrap(fn) if fn else wrap


@dataclass
class Step:
    """One beat of the loop, as the reports replay it."""
    kind: str                # "task" | "think" | "say" | "act" | "observe" | "answer" | "note"
    text: str = ""
    tool: str = ""
    args: dict = field(default_factory=dict)
    turn: int = 0
    tokens: int = 0
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


@dataclass
class Trajectory:
    task: str
    steps: list[Step] = field(default_factory=list)
    answer: str = ""
    turns: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    stopped: str = ""        # why the loop ended: "answer" | "max_turns" | "done" | ...

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(s: str) -> "Trajectory":
        d = json.loads(s)
        d["steps"] = [Step(**x) for x in d["steps"]]
        return Trajectory(**d)


class TinyAgent:
    def __init__(self, brain: Brain, tools: list[Tool] | None = None, system: str = "",
                 effort: str = "off", max_turns: int = 20, max_tokens: int = 4096,
                 on_step: Callable[[Trajectory], None] | None = None,
                 done: Callable[[], bool] | None = None, temperature: float | None = None):
        self.brain = brain
        self.tools = {t.name: t for t in (tools or [])}
        self.system = system
        self.effort = effort
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.on_step = on_step
        self.done = done              # an environment can end the episode (goal reached)
        self.temperature = temperature
        # Images a tool wants the model to see (base64 PNGs). Tool results must be text, so they
        # go back as one user message with the pictures after the turn's tool results (chapter 9).
        self.attachments: list[str] = []

    async def run(self, task: str, messages: list[dict] | None = None) -> Trajectory:
        traj = Trajectory(task=task)
        msgs = messages if messages is not None else (
            ([{"role": "system", "content": self.system}] if self.system else [])
            + [{"role": "user", "content": task}])
        traj.steps.append(Step("task", task))
        t0 = time.time()
        schemas = [t.schema() for t in self.tools.values()] or None
        for turn in range(1, self.max_turns + 1):
            traj.turns = turn
            reply: Reply = await self.brain.chat(msgs, tools=schemas, effort=self.effort,
                                                 max_tokens=self.max_tokens, temperature=self.temperature)
            traj.prompt_tokens += reply.prompt_tokens
            traj.completion_tokens += reply.completion_tokens
            msgs.append(reply.message())
            if reply.reasoning:
                traj.steps.append(Step("think", reply.reasoning, turn=turn, tokens=reply.completion_tokens,
                                       seconds=reply.seconds))
            if not reply.tool_calls:
                traj.answer = reply.content
                traj.steps.append(Step("answer", reply.content, turn=turn, tokens=reply.completion_tokens,
                                       seconds=reply.seconds))
                traj.stopped = "answer"
                break
            if reply.content.strip():
                traj.steps.append(Step("say", reply.content, turn=turn))
            for call in reply.tool_calls:
                traj.tool_calls += 1
                args = call.args()
                traj.steps.append(Step("act", "", tool=call.name, args=args, turn=turn,
                                       tokens=reply.completion_tokens, seconds=reply.seconds))
                result = await self.call_tool(call.name, args, call.arguments)
                msgs.append({"role": "tool", "tool_call_id": call.id, "content": result})
                traj.steps.append(Step("observe", result, tool=call.name, turn=turn))
            if self.attachments:
                msgs.append({"role": "user", "content": [
                    {"type": "text", "text": "What your camera sees now:"},
                    *[{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}"}} for b in self.attachments]]})
                traj.steps.append(Step("observe", f"[{len(self.attachments)} image(s)]", tool="camera", turn=turn,
                                       extra={"images": list(self.attachments)}))
                self.attachments = []
            if self.on_step:
                self.on_step(traj)
            if self.done and self.done():
                traj.stopped = "done"
                break
        else:
            traj.stopped = "max_turns"
        traj.seconds = time.time() - t0
        self.messages = msgs
        if self.on_step:
            self.on_step(traj)
        return traj

    async def call_tool(self, name: str, args: dict, raw: str) -> str:
        """Run one tool. Failures go back to the model as text: it should see the error and
        adapt, the same way a person reads an error message."""
        t = self.tools.get(name)
        if t is None:
            return json.dumps({"error": f"unknown tool {name!r}; available: {sorted(self.tools)}"})
        if raw and not args and raw.strip() not in ("", "{}"):
            return json.dumps({"error": "arguments were not valid JSON"})
        try:
            return await t(**args)
        except TypeError as e:
            return json.dumps({"error": f"bad arguments: {e}"})
        except Exception as e:  # noqa: BLE001
            return json.dumps({"error": f"{type(e).__name__}: {e}"[:1500]})


async def gather_limited(coros: list[Awaitable], limit: int = 8) -> list:
    """asyncio.gather with at most `limit` running at once."""
    sem = asyncio.Semaphore(limit)

    async def one(c):
        async with sem:
            return await c
    return await asyncio.gather(*(one(c) for c in coros))
