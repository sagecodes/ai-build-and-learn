"""Countdown puzzles: reach the target with every given number exactly once, using + - * /.

The reward is a program, not a judge: parse the expression in <answer>...</answer>,
check it uses exactly the given numbers, evaluate it exactly (fractions, so 7/2*2 is 7).
That makes this a clean RL task: right or wrong, no partial credit to game.

Puzzles are generated with a known solution (a random expression tree over the
numbers), so every one is solvable; the model may find a different solution.
"""

from __future__ import annotations

import ast
import asyncio
import random
import re
import time
from fractions import Fraction

from config import SAMPLING

PROMPT = (
    "Countdown puzzle. Using each of the numbers {nums} exactly once, and only + - * / and "
    "parentheses, write an expression that equals {target}. Division must be exact.\n"
    "Show brief working, then give only the final expression inside <answer></answer>."
)


# ── puzzles ─────────────────────────────────────────────────────────────────────

def _combine(rng: random.Random, items: list[tuple[Fraction, str]]) -> tuple[Fraction, str] | None:
    """Fold numbers into one value by random binary ops, keeping integers > 0."""
    items = items[:]
    while len(items) > 1:
        i, j = rng.sample(range(len(items)), 2)
        (a, ea), (b, eb) = items[i], items[j]
        ops = [("+", a + b), ("*", a * b)]
        if a - b > 0:
            ops.append(("-", a - b))
        if b != 0 and (a / b).denominator == 1 and a / b > 1:
            ops.append(("/", a / b))
        op, v = rng.choice(ops)
        items = [x for k, x in enumerate(items) if k not in (i, j)] + [(v, f"({ea} {op} {eb})")]
    v, e = items[0]
    return (v, e) if v.denominator == 1 and 0 < v <= 999 else None


def make_puzzle(rng: random.Random, n_numbers: int) -> dict:
    while True:
        nums = [rng.choice([rng.randint(1, 10), rng.randint(1, 10), rng.choice([25, 50, 75, 100]),
                            rng.randint(2, 30)]) for _ in range(n_numbers)]
        got = _combine(rng, [(Fraction(n), str(n)) for n in nums])
        if got and got[0] not in nums:
            return {"numbers": nums, "target": int(got[0]), "solution": got[1][1:-1],
                    "n": n_numbers, "prompt": PROMPT.format(nums=nums, target=int(got[0]))}


def make_puzzles(count: int, sizes=(5, 6, 7), seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    return [make_puzzle(rng, sizes[i % len(sizes)]) for i in range(count)]


# ── reward ──────────────────────────────────────────────────────────────────────

def _eval(node) -> Fraction:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return Fraction(node.value)
    if isinstance(node, ast.BinOp):
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b  # ZeroDivisionError -> caught by the caller
    raise ValueError("only integers and + - * / allowed")


def answer_of(text: str) -> str | None:
    m = re.findall(r"<answer>(.*?)</answer>", text or "", re.DOTALL)
    return m[-1].strip() if m else None


def check(text: str, numbers: list[int], target: int) -> tuple[float, str]:
    """(reward, reason). 1.0 only for a valid expression that hits the target."""
    expr = answer_of(text)
    if expr is None:
        return 0.0, "no <answer>"
    expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-").split("=")[0].strip()
    try:
        tree = ast.parse(expr, mode="eval").body
        used = sorted(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant))
        if used != sorted(numbers):
            return 0.0, "wrong numbers"
        if _eval(tree) != target:
            return 0.0, "wrong value"
    except ZeroDivisionError:
        return 0.0, "divides by zero"
    except (SyntaxError, ValueError):
        return 0.0, "not an expression"
    return 1.0, "correct"


# ── sampling through vLLM ───────────────────────────────────────────────────────

async def wait_ready(base: str, timeout_s: int = 1800) -> None:
    import httpx

    t0 = time.time()
    async with httpx.AsyncClient(timeout=10) as c:
        while time.time() - t0 < timeout_s:
            try:
                if (await c.get(f"{base}/health")).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(10)
    raise TimeoutError(f"{base} not ready after {timeout_s}s")


async def sample_all(base: str, model: str, puzzles: list[dict], k: int, max_tokens: int,
                     concurrency: int = 16, effort: str = "off", on_done=None) -> list[list[dict]]:
    """`k` samples per puzzle (one request with n=k, so the prompt is prefilled once)."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=f"{base}/v1", api_key="none", timeout=3600)
    s = SAMPLING["instruct" if effort == "off" else "thinking"]
    sem = asyncio.Semaphore(concurrency)
    out: list[list[dict] | None] = [None] * len(puzzles)
    done = 0

    async def one(i: int):
        nonlocal done
        p = puzzles[i]
        async with sem:
            try:
                r = await client.chat.completions.create(
                    model=model, n=k, max_tokens=max_tokens,
                    messages=[{"role": "user", "content": p["prompt"]}],
                    temperature=s["temperature"], top_p=s["top_p"], presence_penalty=s["presence_penalty"],
                    extra_body={"top_k": s["top_k"], "chat_template_kwargs": {"reasoning_effort": effort}})
                outs = []
                for c in r.choices:
                    rew, why = check(c.message.content or "", p["numbers"], p["target"])
                    outs.append({"text": c.message.content or "", "reward": rew, "why": why,
                                 "truncated": c.finish_reason == "length"})
                # usage is summed over the n choices
                for o in outs:
                    o["tokens"] = r.usage.completion_tokens / len(outs)
            except Exception as e:
                outs = [{"text": "", "reward": 0.0, "why": f"error {e!r}"[:200], "truncated": False,
                         "tokens": 0}] * k
        out[i] = outs
        done += 1
        if on_done:
            on_done(done)

    await asyncio.gather(*(one(i) for i in range(len(puzzles))))
    return out  # type: ignore[return-value]
