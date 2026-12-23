"""The agent's brain: one chat call against an OpenAI-compatible endpoint.

Everything an agent does goes through `Brain.chat`, so this is also where the numbers the
reports need are collected: tokens in and out, seconds, the model's thinking (Qwen4 returns
it separately as `reasoning_content`), and any tool calls.

Qwen4's chat template takes a `reasoning_effort` (off / low / high / xhigh): how long it may
think before it answers. The book's chapter 3 is about exactly that dial.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field

from config import BASE_URL, MODEL

# Sampling from the model card: thinking and non-thinking modes want different settings.
SAMPLING = {
    "thinking": dict(temperature=1.0, top_p=0.95, extra={"top_k": 20}),
    "instruct": dict(temperature=0.7, top_p=0.8, extra={"top_k": 20, "presence_penalty": 1.5}),
}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON text, exactly as the model wrote it

    def args(self) -> dict:
        try:
            v = json.loads(self.arguments or "{}")
            return v if isinstance(v, dict) else {}
        except json.JSONDecodeError:
            return {}


@dataclass
class Reply:
    content: str
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    finish_reason: str = ""

    def message(self) -> dict:
        """This reply as the assistant turn to append to the conversation."""
        out: dict = {"role": "assistant", "content": self.content}
        if self.reasoning:
            out["reasoning_content"] = self.reasoning
        if self.tool_calls:
            out["tool_calls"] = [{"id": c.id, "type": "function",
                                  "function": {"name": c.name, "arguments": c.arguments}}
                                 for c in self.tool_calls]
        return out


class Brain:
    """A thin async client with a concurrency cap (one Spark serves everything)."""

    def __init__(self, base_url: str = BASE_URL, model: str = MODEL, concurrency: int = 16,
                 timeout: float = 900):
        from openai import AsyncOpenAI
        self.model = model
        self.client = AsyncOpenAI(base_url=base_url, api_key="none", timeout=timeout, max_retries=3)
        self.sem = asyncio.Semaphore(concurrency)
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    async def chat(self, messages: list[dict], tools: list[dict] | None = None, effort: str = "off",
                   max_tokens: int = 4096, temperature: float | None = None, top_p: float | None = None,
                   tool_choice: str = "auto", n: int = 1,
                   stop: list[str] | None = None) -> Reply | list[Reply]:
        mode = SAMPLING["instruct" if effort == "off" else "thinking"]
        kwargs: dict = dict(model=self.model, messages=messages, max_tokens=max_tokens, n=n,
                            temperature=mode["temperature"] if temperature is None else temperature,
                            top_p=mode["top_p"] if top_p is None else top_p,
                            extra_body={**mode["extra"],
                                        "chat_template_kwargs": {"reasoning_effort": effort}})
        if tools:
            kwargs.update(tools=tools, tool_choice=tool_choice)
        if stop:
            kwargs["stop"] = stop
        # Streamed: the vLLM app sits behind Knative, which drops a request that has not started
        # replying within ~5 minutes. A long reasoning answer can take longer than that, so the
        # reply is streamed (the first bytes arrive at once) and reassembled here.
        kwargs.update(stream=True, stream_options={"include_usage": True})
        acc: dict[int, dict] = {}
        usage = None
        async with self.sem:
            t0 = time.time()
            stream = await self.client.chat.completions.create(**kwargs)
            async for chunk in stream:
                if chunk.usage:
                    usage = chunk.usage
                for ch in chunk.choices:
                    a = acc.setdefault(ch.index, {"content": [], "reasoning": [], "calls": {}, "finish": ""})
                    d = ch.delta
                    if d.content:
                        a["content"].append(d.content)
                    r = getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
                    if r:
                        a["reasoning"].append(r)
                    for tc in d.tool_calls or []:
                        c = a["calls"].setdefault(tc.index, {"id": "", "name": "", "args": []})
                        c["id"] = tc.id or c["id"]
                        if tc.function and tc.function.name:
                            c["name"] = tc.function.name
                        if tc.function and tc.function.arguments:
                            c["args"].append(tc.function.arguments)
                    if ch.finish_reason:
                        a["finish"] = ch.finish_reason
            dt = time.time() - t0
        if usage is None and not any(a["finish"] for a in acc.values()):
            # The stream closed without a finish_reason or a usage chunk: a proxy cut it off
            # (the onebox's Knative queue-proxy kills a request at its timeout, even mid-stream,
            # and the client sees a clean end). Fail loudly instead of returning an empty reply
            # that would be graded as a wrong answer.
            raise RuntimeError(f"brain stream cut off after {dt:.0f}s with no finish_reason "
                               "(Knative request timeout? raise the app's flyte.app.Timeouts)")
        self.calls += 1
        self.prompt_tokens += usage.prompt_tokens if usage else 0
        self.completion_tokens += usage.completion_tokens if usage else 0
        replies = []
        for i in sorted(acc) or [0]:
            a = acc.get(i, {"content": [], "reasoning": [], "calls": {}, "finish": ""})
            calls = [ToolCall(c["id"] or f"call_{i}_{k}", c["name"], "".join(c["args"]) or "{}")
                     for k, c in sorted(a["calls"].items())]
            replies.append(Reply(content="".join(a["content"]), reasoning="".join(a["reasoning"]), tool_calls=calls,
                                 prompt_tokens=usage.prompt_tokens if usage else 0,
                                 # with n > 1 the usage is for all choices together
                                 completion_tokens=(usage.completion_tokens if usage else 0) // max(1, n),
                                 seconds=dt, finish_reason=a["finish"]))
        return replies[0] if n == 1 else replies

    async def ask(self, prompt: str, system: str = "", **kw) -> Reply:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return await self.chat(msgs, **kw)

    def usage(self) -> dict:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens}
