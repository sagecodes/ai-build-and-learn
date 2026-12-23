"""MATH problems, answer grading, and a concurrent client for the vLLM server.

Train prompts come from the MATH train split (EleutherAI/hendrycks_math); evaluation
uses MATH-500, which is drawn from the test split, so the two never overlap.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time

from config import SAMPLING

INSTRUCTION = "\n\nPut the final answer in \\boxed{}."
SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
            "number_theory", "prealgebra", "precalculus")


# ── data ────────────────────────────────────────────────────────────────────────

def last_boxed(text: str) -> str | None:
    """Contents of the last \\boxed{...}, braces balanced."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    i += len("\\boxed{")
    depth, j = 1, i
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i:j - 1] if depth == 0 else None


def norm(ans: str) -> str:
    s = ans.strip().strip("$").replace(" ", "").replace("\\!", "").replace("\\,", "")
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    s = re.sub(r"\\(d|t)?frac", r"\\frac", s)
    s = s.replace("\\left", "").replace("\\right", "").replace("^\\circ", "").replace("^{\\circ}", "")
    s = s.rstrip(".").removesuffix("\\%").removesuffix("%")
    try:
        return f"{float(s.replace(',', '')):.6g}"
    except ValueError:
        return s


def correct(response: str, answer: str) -> bool:
    got = last_boxed(response or "")
    return got is not None and norm(got) == norm(answer)


def train_problems(n: int, levels=(3, 4, 5), seed: int = 0) -> list[dict]:
    """`n` MATH train problems at `levels`, shuffled across subjects."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rows = []
    for subj in SUBJECTS:
        path = hf_hub_download("EleutherAI/hendrycks_math", f"{subj}/train-00000-of-00001.parquet",
                               repo_type="dataset")
        for r in pq.read_table(path).to_pylist():
            lvl = r["level"].removeprefix("Level ")
            ans = last_boxed(r["solution"])
            if lvl.isdigit() and int(lvl) in levels and ans:
                rows.append({"problem": r["problem"], "answer": ans, "level": int(lvl),
                             "subject": subj})
    random.Random(seed).shuffle(rows)
    return rows[:n]


def test_problems(n: int) -> list[dict]:
    """`n` MATH-500 problems, spread evenly over the set (it is sorted by nothing useful)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset")
    rows = [json.loads(line) for line in open(path)]
    step = max(1, len(rows) // n)
    return [{"problem": r["problem"], "answer": r["answer"], "level": r["level"],
             "subject": r["subject"]} for r in rows[::step][:n]]


# ── talking to vLLM ─────────────────────────────────────────────────────────────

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


async def solve(client, model: str, problem: str, effort: str, max_tokens: int) -> dict:
    """One completion; returns the visible answer, the thinking, and token counts."""
    s = SAMPLING["instruct" if effort == "off" else "thinking"]
    t0 = time.perf_counter()
    r = await client.chat.completions.create(
        model=model, max_tokens=max_tokens,
        messages=[{"role": "user", "content": problem + INSTRUCTION}],
        temperature=s["temperature"], top_p=s["top_p"], presence_penalty=s["presence_penalty"],
        extra_body={"top_k": s["top_k"], "chat_template_kwargs": {"reasoning_effort": effort}},
    )
    m = r.choices[0].message
    extra = m.model_extra or {}
    return {
        "content": m.content or "",
        "reasoning": extra.get("reasoning_content") or extra.get("reasoning") or "",
        "tokens": r.usage.completion_tokens,
        "seconds": round(time.perf_counter() - t0, 2),
        "truncated": r.choices[0].finish_reason == "length",
    }


async def solve_all(base: str, model: str, rows: list[dict], effort: str, max_tokens: int,
                    concurrency: int, on_done=None) -> list[dict]:
    """Solve every row with bounded concurrency; `on_done(i, n_done)` after each."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=f"{base}/v1", api_key="none", timeout=3600)
    sem = asyncio.Semaphore(concurrency)
    out: list[dict | None] = [None] * len(rows)
    done = 0

    async def one(i: int):
        nonlocal done
        async with sem:
            try:
                res = await solve(client, model, rows[i]["problem"], effort, max_tokens)
            except Exception as e:  # one bad request shouldn't sink a long run
                res = {"content": "", "reasoning": "", "tokens": 0, "seconds": 0.0,
                       "truncated": False, "error": repr(e)[:300]}
        res["correct"] = correct(res["content"], rows[i]["answer"])
        out[i] = {**rows[i], **res}
        done += 1
        if on_done:
            on_done(i, done)

    await asyncio.gather(*(one(i) for i in range(len(rows))))
    return out  # type: ignore[return-value]
