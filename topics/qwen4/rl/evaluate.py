"""Did RL work? Base vs GRPO on held-out Countdown puzzles, through the live vLLM server.

The puzzles come from a different seed than training, so none were trained on. Both
models answer with thinking off, 4 samples per puzzle, scored by the same program that
gave the reward.

    flyte run evaluate.py evaluate
"""

from __future__ import annotations

import statistics

import flyte

import report as R
from config import ADAPTER_NAME, SERVED_NAME, VLLM_URL, client_env
from countdown import make_puzzles, sample_all, wait_ready
from server_control import start_server

eval_env = client_env.clone_with(name="qwen4-rl-eval")


@eval_env.task(report=True)
async def evaluate(n: int = 150, k: int = 4, max_tokens: int = 768, adapter: str = ADAPTER_NAME,
                   seed: int = 12345) -> str:
    R.set_live_title(f"<h2>Did RL work? {n} held-out Countdown puzzles</h2>")
    await start_server()
    R.live(R.progress("waiting for the vLLM server", 0.0))
    await wait_ready(VLLM_URL)

    puzzles = make_puzzles(n, seed=seed)
    models = {"base": SERVED_NAME, "GRPO": adapter}
    res = {}
    for mi, (label, model) in enumerate(models.items()):
        res[label] = await sample_all(
            VLLM_URL, model, puzzles, k, max_tokens, concurrency=16,
            on_done=lambda d, mi=mi, label=label: d % 10 == 0 and R.live(R.progress(
                f"{label}: {d}/{n}", (mi + d / n) / len(models))))

    def rate(label, idx=None):
        idx = range(n) if idx is None else idx
        return statistics.mean(s["reward"] for i in idx for s in res[label][i])

    def toks(label):
        return statistics.mean(s["tokens"] for ss in res[label] for s in ss)

    sizes = sorted({p["n"] for p in puzzles})
    tab = [[f"{sz} numbers", *[f"{rate(m, [i for i, p in enumerate(puzzles) if p['n'] == sz]):.0%}"
                               for m in models]] for sz in sizes]
    tab.append(["all", *[f"<b>{rate(m):.0%}</b>" for m in models]])
    tab.append(["mean tokens", *[f"{toks(m):.0f}" for m in models]])
    tab.append([f"ran out of {max_tokens} tokens",
                *[f"{statistics.mean(s['truncated'] for ss in res[m] for s in ss):.0%}" for m in models]])

    def whys(label):
        c: dict[str, int] = {}
        for ss in res[label]:
            for s in ss:
                c[s["why"]] = c.get(s["why"], 0) + 1
        return sorted(((w, v / (n * k)) for w, v in c.items()), key=lambda x: -x[1])

    pr = {m: [statistics.mean(s["reward"] for s in res[m][i]) for i in range(n)] for m in models}
    gained = sorted(range(n), key=lambda i: pr["base"][i] - pr["GRPO"][i])[:3]

    def card(i):
        b = max(res["base"][i], key=lambda s: s["reward"])
        g = max(res["GRPO"][i], key=lambda s: s["reward"])
        return R.row(
            R.chat_card(puzzles[i]["prompt"], b["text"][-900:], title=f"base: {pr['base'][i]:.0%} of {k}",
                        meta=f"best of {k}: {b['why']}", width=470),
            R.chat_card(puzzles[i]["prompt"], g["text"][-900:], title=f"GRPO: {pr['GRPO'][i]:.0%} of {k}",
                        meta=f"best of {k}: {g['why']}", width=470))

    R.live(
        R.intro(
            f"On puzzles it never trained on, the GRPO adapter solves <b>{rate('GRPO'):.0%}</b> of "
            f"attempts against <b>{rate('base'):.0%}</b> for the base model, with thinking off for "
            f"both, using {toks('GRPO'):.0f} vs {toks('base'):.0f} tokens per answer."),
        R.table(["", *models], tab, caption=f"pass rate over {k} samples per puzzle"),
        R.row(R.bars(whys("base"), "base: how attempts ended", fmt="{:.0%}"),
              R.bars(whys("GRPO"), "GRPO: how attempts ended", fmt="{:.0%}")),
        R.explain(
            how="Every attempt is checked by the reward program: valid expression, exactly the "
                "given numbers, exact value.",
            notice="RL only ever saw a 0 or a 1. Any change in how attempts fail (wrong numbers, "
                   "wrong value, running out of tokens) is behaviour it found on its own."),
        R.h3("Biggest gains"),
        *[card(i) for i in gained],
    )
    return f"base {rate('base'):.3f}  GRPO {rate('GRPO'):.3f}"


if __name__ == "__main__":
    flyte.init_from_config()
    run = flyte.run(evaluate)
    print(run.url)
