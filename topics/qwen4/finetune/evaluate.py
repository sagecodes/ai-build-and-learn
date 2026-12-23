"""Did it work? Base vs fine-tuned Qwen4 on held-out MATH-500, through the live server.

Three contestants:

    base     off    the starting point: no thinking, rambles
    base     low    the teacher: thinks first, then writes the answer
    student  off    no thinking, trained on the teacher's answers (LoRA or fft)

The question is where the student lands between them on accuracy and on tokens spent.

Two tasks, because one GPU serves one model at a time. `eval_base` scores the base model
while it's still being served (before training; cached, so later runs on the same problems
reuse it). `evaluate` scores the student after the redeploy and draws the comparison. A
LoRA student is served next to the base; an fft student replaces it.

    flyte run evaluate.py evaluate --model qwen4-35b-a3b-sft      # scores the base too
"""

from __future__ import annotations

import json
import statistics
import time

import flyte
from flyte.io import File

import report as R
from config import ADAPTER_NAME, SERVED_NAME, VLLM_URL, client_env
from mathdata import solve_all, test_problems, wait_ready
from server_control import start_server

eval_env = client_env.clone_with(name="qwen4-ft-eval")


def _summary(res: list[dict]) -> dict:
    return {
        "acc": sum(r["correct"] for r in res) / len(res),
        "tokens": statistics.mean(r["tokens"] for r in res),
        "median_tokens": statistics.median(r["tokens"] for r in res),
        "seconds": statistics.mean(r["seconds"] for r in res),
        "truncated": sum(r["truncated"] for r in res),
    }


BASE_CONTESTANTS = [("base · off", SERVED_NAME, "off"), ("base · low", SERVED_NAME, "low")]


async def _score(contestants, rows, max_tokens: int, concurrency: int) -> dict[str, list[dict]]:
    results: dict[str, list[dict]] = {}
    for ci, (label, model, effort) in enumerate(contestants):
        t0 = time.time()

        def on_done(i, k, label=label, ci=ci, t0=t0):
            if k % 10 == 0 or k == len(rows):
                R.live(R.progress(f"{label}: {k}/{len(rows)} ({time.time() - t0:.0f}s)",
                                  (ci + k / len(rows)) / len(contestants)))

        results[label] = await solve_all(VLLM_URL, model, rows, effort, max_tokens, concurrency, on_done)
    return results


@eval_env.task(report=True, cache="auto")
async def eval_base(n: int = 250, max_tokens: int = 16000, concurrency: int = 32) -> File:
    """Score the base model (thinking off and low) while it's served. Runs before training."""
    R.set_live_title(f"<h2>Baseline: the base model on {n} held-out MATH-500 problems</h2>")
    await start_server()
    await wait_ready(VLLM_URL)
    results = await _score(BASE_CONTESTANTS, test_problems(n), max_tokens, concurrency)
    s = {k: _summary(v) for k, v in results.items()}
    R.live(R.table(["", *s], [["accuracy", *[f"{v['acc']:.1%}" for v in s.values()]],
                              ["mean tokens", *[f"{v['tokens']:,.0f}" for v in s.values()]]]))
    path = "/tmp/baseline.json"
    json.dump(results, open(path, "w"))
    return await File.from_local(path)


@eval_env.task(report=True)
async def evaluate(
    n: int = 250,
    model: str = ADAPTER_NAME,
    method: str = "lora",
    baseline: File | None = None,
    max_tokens: int = 16000,
    concurrency: int = 32,
) -> str:
    """Score the fine-tuned `model` (thinking off) and compare it with the base model."""
    adapter = model
    R.set_live_title(f"<h2>Did the fine-tune work? MATH-500, {n} held-out problems</h2>")
    await start_server()
    R.live(R.progress("waiting for the vLLM server", 0.0))
    await wait_ready(VLLM_URL)

    rows = test_problems(n)
    if baseline is not None:
        results = json.load(open(await baseline.download()))
    else:  # standalone: the base model must be served too (LoRA)
        results = await _score(BASE_CONTESTANTS, rows, max_tokens, concurrency)
    results.update(await _score([(f"{method} · off", model, "off")], rows, max_tokens, concurrency))

    s = {k: _summary(v) for k, v in results.items()}
    labels = list(results)
    base_off, base_low, student = labels

    # Problems the student now gets right that base-off got wrong, and the reverse.
    fixed = [i for i in range(len(rows)) if results[student][i]["correct"] and not results[base_off][i]["correct"]]
    broke = [i for i in range(len(rows)) if not results[student][i]["correct"] and results[base_off][i]["correct"]]

    levels = sorted({r["level"] for r in rows})
    level_rows = []
    for lv in levels:
        idx = [i for i, r in enumerate(rows) if r["level"] == lv]
        level_rows.append([f"level {lv} ({len(idx)})"] + [
            f"{sum(results[k][i]['correct'] for i in idx) / len(idx):.0%}" for k in labels])

    gap = s[base_low]["acc"] - s[base_off]["acc"]
    closed = (s[student]["acc"] - s[base_off]["acc"]) / gap if gap > 0 else float("nan")
    tok_ratio = s[student]["tokens"] / s[base_off]["tokens"]

    def card(i: int, title: str) -> str:
        a, b = results[base_off][i], results[student][i]
        return R.row(
            R.chat_card(rows[i]["problem"], a["content"][-1500:], title=f"{base_off}: {'✓' if a['correct'] else '✗'}",
                        meta=f"{a['tokens']} tokens · answer {R.esc(rows[i]['answer'])}", width=480),
            R.chat_card(rows[i]["problem"], b["content"][-1500:], title=f"{student}: {'✓' if b['correct'] else '✗'}",
                        meta=f"{b['tokens']} tokens", width=480))

    page = [
        R.intro(
            f"The {'LoRA' if method == 'lora' else 'fully fine-tuned'} student "
            f"(<code>{R.esc(adapter)}</code>, thinking off) scores "
            f"<b>{s[student]['acc']:.0%}</b>, against <b>{s[base_off]['acc']:.0%}</b> for the base model "
            f"with thinking off and <b>{s[base_low]['acc']:.0%}</b> for the base model thinking at low "
            f"effort. "
            + (f"That closes <b>{closed:.0%}</b> of the gap between them " if gap > 0 else "")
            + f"while spending <b>{s[student]['tokens']:,.0f}</b> tokens per answer on average "
              f"({tok_ratio:.2f}x base-off, {s[student]['tokens'] / s[base_low]['tokens']:.2f}x the thinking teacher)."),
        R.line_chart(
            {k: [(s[k]["tokens"], s[k]["acc"] * 100)] for k in labels},
            "accuracy vs tokens spent per answer", "mean completion tokens (thinking included)",
            "accuracy (%)", markers=True),
        R.explain(
            how="One point per contestant. Up is more accurate; left is cheaper. Thinking tokens "
                "count: the teacher pays for its thinking on every request.",
            notice="The fine-tune moves only the student point. If it moved up and left of base-off, "
                   "the model learned to write the post-thinking answer without paying for the thinking."),
        R.table(["", *labels], [
            ["accuracy", *[f"{s[k]['acc']:.1%}" for k in labels]],
            ["mean tokens", *[f"{s[k]['tokens']:,.0f}" for k in labels]],
            ["median tokens", *[f"{s[k]['median_tokens']:,.0f}" for k in labels]],
            ["mean seconds (at concurrency %d)" % concurrency, *[f"{s[k]['seconds']:.1f}" for k in labels]],
            [f"hit max_tokens ({max_tokens:,})", *[str(s[k]["truncated"]) for k in labels]],
        ]),
        R.h3("By difficulty"),
        R.table(["", *labels], level_rows),
        R.h3(f"Fixed by the fine-tune: {len(fixed)}   ·   broken by it: {len(broke)}"),
        R.explain(how="The same problem answered by base-off (left) and the student (right). "
                      "Long answers show their last 1,500 characters, where the boxed answer is."),
    ]
    page += [card(i, "fixed") for i in fixed[:3]]
    if broke:
        page.append(R.details(f"{len(broke)} problems the fine-tune broke", "".join(card(i, "broke") for i in broke[:3])))
    R.live(*page)
    return "\n".join(f"{k}: acc {v['acc']:.3f}, tokens {v['tokens']:.0f}" for k, v in s.items())


if __name__ == "__main__":
    flyte.init_from_config()
    run = flyte.run(evaluate)
    print(run.url)
