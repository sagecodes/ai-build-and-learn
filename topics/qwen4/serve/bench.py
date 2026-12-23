"""Benchmark the served Qwen4 from inside the cluster, with a Flyte report.

Three questions, all measured against the live vLLM app (deploy `vllm_server.py` first):

  1. The effort ladder: what does each `reasoning_effort` level ("off", "low", "high",
     "xhigh") buy in accuracy, and what does it cost in tokens and seconds? Graded on
     hard competition math (MATH-500, level 5), so there is headroom to buy.
  2. Throughput: aggregate and per-stream tokens/s, and time-to-first-token, as
     concurrency rises. A 3B-active MoE should scale well on one GPU.
  3. MTP: how many of the multi-token-prediction drafts the model accepts (scraped from
     vLLM's Prometheus metrics). Run once with MTP and once without for the speed A/B:

    flyte run bench.py bench                                      # vs qwen4-vllm
    QWEN4_MTP=0 python vllm_server.py && \
      flyte run bench.py bench --app qwen4-vllm-nomtp --label no-MTP
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import statistics
import time

import flyte

import report as R
from config import CKPT, REASONING_EFFORTS, SAMPLING, app_url, client_env

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

bench_env = client_env.clone_with(name="qwen4-bench")


# ── grading ─────────────────────────────────────────────────────────────────────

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
    got = last_boxed(response)
    return got is not None and norm(got) == norm(answer)


def load_problems(n: int, level: int) -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset")
    rows = [json.loads(line) for line in open(path)]
    rows = [r for r in rows if r["level"] == level]
    return rows[:n]


# ── measurement ─────────────────────────────────────────────────────────────────

async def one_request(client, model: str, messages: list[dict], max_tokens: int,
                      effort: str, sampling: dict) -> dict:
    """Stream one chat completion; return text, reasoning, token counts, TTFT, latency."""
    t0 = time.perf_counter()
    ttft = None
    content, reasoning = [], []
    usage = None
    extra = {k: v for k, v in sampling.items() if k in ("top_k", "min_p")}
    stream = await client.chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens, stream=True,
        stream_options={"include_usage": True},
        temperature=sampling["temperature"], top_p=sampling["top_p"],
        presence_penalty=sampling["presence_penalty"],
        extra_body={**extra, "chat_template_kwargs": {"reasoning_effort": effort}},
    )
    finish = None
    async for chunk in stream:
        if chunk.usage:
            usage = chunk.usage
        if not chunk.choices:
            continue
        d = chunk.choices[0].delta
        r = getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
        if (r or d.content) and ttft is None:
            ttft = time.perf_counter() - t0
        if r:
            reasoning.append(r)
        if d.content:
            content.append(d.content)
        finish = chunk.choices[0].finish_reason or finish
    return {
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "completion_tokens": usage.completion_tokens if usage else 0,
        "ttft": ttft or 0.0,
        "latency": time.perf_counter() - t0,
        "truncated": finish == "length",
    }


async def spec_metrics(base: str) -> dict[str, float]:
    """Accepted/drafted token counters from vLLM's Prometheus endpoint."""
    import httpx

    async with httpx.AsyncClient(timeout=10) as c:
        text = (await c.get(f"{base}/metrics")).text
    out: dict[str, float] = {}
    for line in text.splitlines():
        for key in ("spec_decode_num_accepted_tokens_total", "spec_decode_num_draft_tokens_total",
                    "spec_decode_num_drafts_total"):
            # `{` so `accepted_tokens_total` doesn't also match `accepted_tokens_per_pos_total`
            if line.startswith(f"vllm:{key}{{"):
                out[key] = out.get(key, 0.0) + float(line.rsplit(" ", 1)[1])
    return out


async def wait_ready(base: str, timeout_s: int = 1800) -> None:
    """Block until the app answers /health (a cold start loads 60 GB)."""
    import httpx

    t0 = time.time()
    async with httpx.AsyncClient(timeout=10) as c:
        while time.time() - t0 < timeout_s:
            try:
                if (await c.get(f"{base}/health")).status_code == 200:
                    log.info(f"server ready after {time.time() - t0:.0f}s")
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(10)
    raise TimeoutError(f"{base} not ready after {timeout_s}s")


# ── the task ────────────────────────────────────────────────────────────────────

@bench_env.task(report=True)
async def bench(
    app: str = CKPT.app_name,
    label: str = "MTP",
    n_problems: int = 40,
    level: int = 5,
    efforts: list[str] = list(REASONING_EFFORTS),
    max_tokens: int = 32768,
    concurrencies: list[int] = [1, 4, 16, 64],
    stream_tokens: int = 512,
) -> str:
    from openai import AsyncOpenAI

    base = app_url(app)
    R.set_live_title(f"<h2>Qwen4 serving benchmark: {R.esc(CKPT.served_name)} ({R.esc(label)})</h2>")
    R.live(R.progress(f"waiting for {base} to come up", 0.0))
    await wait_ready(base)
    client = AsyncOpenAI(base_url=f"{base}/v1", api_key="none", timeout=3600)
    results: dict = {"label": label, "app": app}

    # ── 1. effort ladder ─────────────────────────────────────────────────────
    problems = load_problems(n_problems, level)
    ladder: dict[str, dict] = {}
    samples: dict[str, list] = {}
    sem = asyncio.Semaphore(16)

    async def solve(p: dict, effort: str) -> dict:
        async with sem:
            msgs = [{"role": "user", "content": p["problem"] +
                     "\n\nPut your final answer in \\boxed{}."}]
            sampling = SAMPLING["instruct" if effort == "off" else "thinking"]
            r = await one_request(client, CKPT.served_name, msgs, max_tokens, effort, sampling)
            r["correct"] = correct(r["content"], p["answer"])
            return r

    for i, effort in enumerate(efforts):
        R.live(R.progress(f"effort ladder: reasoning_effort={effort} on {len(problems)} "
                          f"level-{level} MATH problems", i / len(efforts)),
               _ladder_section(ladder, level, len(problems)))
        t0 = time.perf_counter()
        rs = await asyncio.gather(*(solve(p, effort) for p in problems))
        ladder[effort] = {
            "accuracy": sum(r["correct"] for r in rs) / len(rs),
            "mean_tokens": statistics.mean(r["completion_tokens"] for r in rs),
            "median_latency_s": statistics.median(r["latency"] for r in rs),
            "truncated": sum(r["truncated"] for r in rs),
            "wall_s": time.perf_counter() - t0,
        }
        samples[effort] = [(problems[k], rs[k]) for k in range(min(3, len(rs)))]
        log.info(f"[{effort}] {json.dumps(ladder[effort])}")
    results["ladder"] = ladder

    # ── 2. throughput vs concurrency ─────────────────────────────────────────
    before = await spec_metrics(base)
    sweep: dict[int, dict] = {}
    story = [{"role": "user", "content": "Write a long, detailed story about a lighthouse "
              "keeper who finds a strange machine washed ashore. Keep going."}]
    for i, c in enumerate(concurrencies):
        R.live(R.progress(f"throughput sweep: {c} concurrent streams", i / len(concurrencies)),
               _ladder_section(ladder, level, len(problems)), _sweep_section(sweep))
        t0 = time.perf_counter()
        rs = await asyncio.gather(*(
            one_request(client, CKPT.served_name, story, stream_tokens, "off", SAMPLING["instruct"])
            for _ in range(c)))
        wall = time.perf_counter() - t0
        toks = sum(r["completion_tokens"] for r in rs)
        sweep[c] = {
            "aggregate_tok_s": toks / wall,
            "per_stream_tok_s": statistics.mean(
                r["completion_tokens"] / max(r["latency"] - r["ttft"], 1e-6) for r in rs),
            "ttft_p50_ms": 1000 * statistics.median(r["ttft"] for r in rs),
        }
        log.info(f"[c={c}] {json.dumps(sweep[c])}")
    results["sweep"] = {str(k): v for k, v in sweep.items()}

    after = await spec_metrics(base)
    acc = after.get("spec_decode_num_accepted_tokens_total", 0) - before.get(
        "spec_decode_num_accepted_tokens_total", 0)
    drafted = after.get("spec_decode_num_draft_tokens_total", 0) - before.get(
        "spec_decode_num_draft_tokens_total", 0)
    results["mtp_acceptance"] = acc / drafted if drafted else None

    R.live(_ladder_section(ladder, level, len(problems)), _sweep_section(sweep),
           _mtp_section(results["mtp_acceptance"]), _samples_section(samples))
    return json.dumps(results)


# ── report sections (all text derived from the measured numbers) ────────────────

def _ladder_section(ladder: dict, level: int, n: int) -> str:
    if not ladder:
        return ""
    rows = [[e, f"{v['accuracy']:.0%}", f"{v['mean_tokens']:.0f}", f"{v['median_latency_s']:.1f}s",
             str(v["truncated"])] for e, v in ladder.items()]
    acc = [(e, 100 * v["accuracy"]) for e, v in ladder.items()]
    tok = [(e, v["mean_tokens"]) for e, v in ladder.items()]
    notice = ""
    if len(ladder) >= 2:
        lo, hi = min(ladder.items(), key=lambda kv: kv[1]["mean_tokens"]), \
            max(ladder.items(), key=lambda kv: kv[1]["accuracy"])
        if hi[0] != lo[0]:
            ratio = hi[1]["mean_tokens"] / max(lo[1]["mean_tokens"], 1)
            notice = (f"Going from <b>{lo[0]}</b> to <b>{hi[0]}</b> moved accuracy from "
                      f"{lo[1]['accuracy']:.0%} to {hi[1]['accuracy']:.0%} and cost "
                      f"{ratio:.1f}x the tokens. With n={n}, one problem is "
                      f"{100 / n:.1f} points, so gaps under ~{2 * 100 * (0.25 / n) ** 0.5:.0f} "
                      f"points are within noise.")
    return (R.h3("1. The reasoning_effort ladder")
            + R.intro(f"Qwen4 exposes thinking as a dial, not a switch: <code>reasoning_effort</code> "
                      f"in the chat template. Each level answered the same {n} level-{level} "
                      f"MATH-500 problems.")
            + R.row(R.bars(acc, "accuracy", unit="%", fmt="{:.0f}"),
                    R.bars(tok, "mean completion tokens (thinking + answer)", fmt="{:.0f}"))
            + R.table(["effort", "accuracy", "mean tokens", "median latency", "hit max_tokens"], rows)
            + R.explain(how="Accuracy is exact match on the last \\boxed{} answer. Tokens include "
                            "the hidden thinking.", notice=notice))


def _sweep_section(sweep: dict) -> str:
    if not sweep:
        return ""
    agg = {"aggregate tok/s": [(c, v["aggregate_tok_s"]) for c, v in sweep.items()],
           "per-stream tok/s": [(c, v["per_stream_tok_s"]) for c, v in sweep.items()]}
    rows = [[c, f"{v['aggregate_tok_s']:.0f}", f"{v['per_stream_tok_s']:.1f}",
             f"{v['ttft_p50_ms']:.0f} ms"] for c, v in sweep.items()]
    cs = sorted(sweep)
    notice = ""
    if len(cs) >= 2:
        a, b = sweep[cs[0]], sweep[cs[-1]]
        notice = (f"From {cs[0]} to {cs[-1]} streams, total throughput grew "
                  f"{b['aggregate_tok_s'] / a['aggregate_tok_s']:.1f}x while each stream slowed "
                  f"from {a['per_stream_tok_s']:.0f} to {b['per_stream_tok_s']:.0f} tok/s.")
    return (R.h3("2. Throughput vs concurrency")
            + R.line_chart(agg, "decode throughput", "concurrent requests", "tokens / s",
                           logx=True, markers=True)
            + R.table(["streams", "aggregate tok/s", "per-stream tok/s", "TTFT p50"], rows)
            + R.explain(how="Each stream generates the same open-ended story (thinking off).",
                        notice=notice))


def _mtp_section(acceptance: float | None) -> str:
    if acceptance is None:
        return (R.h3("3. Multi-token prediction")
                + R.intro("This server ran without speculative decoding (no draft counters)."))
    return (R.h3("3. Multi-token prediction")
            + R.intro(f"Qwen4's MTP head drafted tokens that the main model accepted "
                      f"<b>{acceptance:.0%}</b> of the time during the throughput sweep. Compare "
                      f"this report's tok/s against a <code>--label no-MTP</code> run to see "
                      f"what that acceptance rate buys."))


def _samples_section(samples: dict) -> str:
    cards = []
    for effort, pairs in samples.items():
        p, r = pairs[0]
        meta = (f"effort={effort} · {r['completion_tokens']} tokens · "
                f"{'✅' if r['correct'] else '❌'} (truth: {R.esc(p['answer'])})")
        cards.append(R.chat_card(p["problem"], r["content"][-1200:], meta=meta, width=900)
                     + R.details(f"thinking ({len(r['reasoning'])} chars)", R.text(r["reasoning"][:6000])))
    return R.h3("Same problem, every effort level") + "".join(cards)


if __name__ == "__main__":
    flyte.init_from_config()
    run = flyte.run(bench)
    print(run.url)
