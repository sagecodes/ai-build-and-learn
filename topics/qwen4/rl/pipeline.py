"""RL post-training of Qwen4-35B-A3B with GRPO, on Countdown puzzles, end to end on Flyte.

Supervised fine-tuning (../finetune) shows the model answers to copy. RL shows it nothing:
the model tries, a program checks each try, and the tries that beat their siblings get
reinforced. GRPO ("group relative policy optimization") is the simplest version that works
for LLMs:

    for each puzzle, sample a GROUP of G answers from the current model
    reward each answer (1 if the expression is valid and hits the target, else 0)
    advantage = (reward - group mean) / group std      <- no value network needed
    push up the log-prob of every token in above-average answers, down in below-average

A group where every answer scores the same teaches nothing (zero advantage), so the
first step spends the fast vLLM server finding puzzles the model solves SOMETIMES:

    filter_learnable   vLLM samples 8 answers per puzzle, keeps 0 < pass rate < 1
    (stop vLLM: one GPU, and the trainer needs 59 GiB of the pool)
    grpo               LoRA on the FP8 base; rollouts with HF generate, on-policy updates
    serve_adapter.py   vLLM again, base + the GRPO adapter side by side
    evaluate.py        held-out puzzles: pass rate, length, failure reasons, before vs after

    python run.py                                   # everything
    flyte run pipeline.py rl --n_puzzles 64 --steps 2   # smoke test
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import statistics
import time

import flyte
from flyte.io import Dir, File

import report as R
from config import (
    BASE_REPO,
    BASE_REVISION,
    LORA_TARGETS,
    PROCESSOR_REPO,
    SERVED_NAME,
    VLLM_URL,
    client_env,
    gpu_env,
)
from countdown import check, make_puzzles, sample_all, wait_ready
from server_control import start_server, stop_server

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

pipeline_env = client_env.clone_with(name="qwen4-rl-pipeline", depends_on=[client_env, gpu_env])


# ── 1. find the learnable puzzles (fast: vLLM) ─────────────────────────────────

@client_env.task(report=True, cache="auto")
async def filter_learnable(
    n_puzzles: int = 240,
    k: int = 8,
    max_tokens: int = 768,  # same budget as GRPO and eval: running out scores 0
    min_rate: float = 0.1,
    max_rate: float = 0.75,
    seed: int = 0,
) -> File:
    """Sample k answers per puzzle with the base model; keep the ones it sometimes solves."""
    R.set_live_title("<h2>Step 1: which puzzles can RL learn from?</h2>")
    await start_server()
    R.live(R.progress("waiting for the vLLM server", 0.0))
    await wait_ready(VLLM_URL)

    puzzles = make_puzzles(n_puzzles, seed=seed)
    t0 = time.time()
    samples = await sample_all(
        VLLM_URL, SERVED_NAME, puzzles, k, max_tokens, concurrency=16,
        on_done=lambda d: d % 16 == 0 and R.live(R.progress(
            f"{d}/{len(puzzles)} puzzles x {k} samples ({time.time() - t0:.0f}s)", d / len(puzzles))))

    rates = [statistics.mean(s["reward"] for s in ss) for ss in samples]
    kept = [{**p, "base_rate": r} for p, r in zip(puzzles, rates) if min_rate <= r <= max_rate]
    path = "/tmp/learnable.jsonl"
    with open(path, "w") as f:
        for p in kept:
            f.write(json.dumps(p) + "\n")

    sizes = sorted({p["n"] for p in puzzles})
    buckets = [("never (0)", lambda r: r == 0), ("sometimes", lambda r: 0 < r < 1),
               ("always (1)", lambda r: r == 1)]
    tab = []
    for n in sizes:
        rs = [r for p, r in zip(puzzles, rates) if p["n"] == n]
        tab.append([f"{n} numbers", f"{statistics.mean(rs):.0%}"] +
                   [f"{sum(f(r) for r in rs) / len(rs):.0%}" for _, f in buckets])
    whys: dict[str, int] = {}
    for ss in samples:
        for s in ss:
            whys[s["why"]] = whys.get(s["why"], 0) + 1
    trunc = sum(s["truncated"] for ss in samples for s in ss) / (len(samples) * k)

    R.live(
        R.intro(
            f"The base model, thinking off, solved <b>{statistics.mean(rates):.0%}</b> of "
            f"{len(puzzles) * k:,} attempts on {len(puzzles)} puzzles. RL can only learn from a "
            f"puzzle where some attempts succeed and some fail, so <b>{len(kept)}</b> puzzles with "
            f"a pass rate between {min_rate:.0%} and {max_rate:.0%} become the training set."),
        R.table(["", "pass rate", *[b for b, _ in buckets]], tab,
                caption="per puzzle size: mean pass rate, and how puzzles split by pass rate"),
        R.row(
            R.bars(sorted(((k_, v / (len(samples) * k)) for k_, v in whys.items()), key=lambda x: -x[1]),
                   "how attempts ended", fmt="{:.0%}"),
            R.bars([(f"{lo:.2f}-{lo + 0.125:.2f}", sum(lo <= r < lo + 0.125 or (lo == 0.875 and r == 1)
                                                       for r in rates) / len(rates))
                    for lo in [i / 8 for i in range(8)]], "puzzles by pass rate", fmt="{:.0%}"),
        ),
        R.explain(
            how="A puzzle the model always solves, or never solves, gives every answer in a GRPO "
                "group the same reward, so the advantage is zero and nothing is learned.",
            notice=f"{trunc:.0%} of attempts ran out of the {max_tokens}-token budget. Those score 0, "
                   f"so RL also pays for being concise."),
    )
    return await File.from_local(path)


# ── 2. GRPO ────────────────────────────────────────────────────────────────────

def _mem_avail_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 2**20
    return float("nan")


@gpu_env.task(report=True)
async def grpo(
    puzzles: File,
    steps: int = 40,
    prompts_per_step: int = 4,
    group: int = 8,
    max_new_tokens: int = 768,
    lr: float = 3e-5,
    lora_r: int = 16,
    temperature: float = 1.0,
    seed: int = 0,
) -> Dir:
    """On-policy GRPO with a LoRA adapter. Returns the adapter."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    R.set_live_title("<h2>Step 2: GRPO on the FP8 base</h2>")
    R.live(R.progress("loading Qwen4-35B-A3B-FP8 (~4 min)", 0.0))
    torch.manual_seed(seed)
    torch.cuda.set_per_process_memory_fraction(0.92)
    rng = random.Random(seed)

    rows = [json.loads(line) for line in open(await puzzles.download())]
    tok = AutoTokenizer.from_pretrained(PROCESSOR_REPO)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(BASE_REPO, revision=BASE_REVISION, dtype=torch.bfloat16,
                                                        device_map={"": 0})
    load_s = time.time() - t0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0, target_modules=LORA_TARGETS,
        task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    eos_ids = model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])

    def prompt_ids(p: dict) -> list[int]:
        enc = tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], add_generation_prompt=True,
                                      tokenize=True, return_dict=True, reasoning_effort="off")
        ids = enc["input_ids"]
        return ids[0] if ids and isinstance(ids[0], list) else list(ids)

    def trim(seq: list[int]) -> list[int]:
        """Completion tokens up to and including the first EOS."""
        for j, t in enumerate(seq):
            if t in eos_ids:
                return seq[:j + 1]
        return [t for t in seq if t != pad_id]

    hist: dict[str, list[tuple[float, float]]] = {"mean reward": [], "groups with signal": []}
    lens: list[tuple[float, float]] = []
    reel: list[str] = []
    gen_tok_s, train_tok_s = [], []
    order = rng.sample(rows, len(rows))
    t_all = time.time()

    for step in range(steps):
        batch = [order[(step * prompts_per_step + i) % len(order)] for i in range(prompts_per_step)]

        # ── rollouts: G samples per prompt, one generate call per prompt (no padding) ──
        model.eval()
        rollouts = []  # (prompt ids, completion ids, reward, why, text)
        tg, ng = time.time(), 0
        with torch.no_grad():
            for p in batch:
                pid = prompt_ids(p)
                x = torch.tensor([pid] * group, device=0)
                out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=True,
                                     temperature=temperature, top_p=1.0, top_k=0,
                                     max_new_tokens=max_new_tokens, pad_token_id=pad_id, use_cache=True)
                for seq in out[:, len(pid):].tolist():
                    comp = trim(seq)
                    text = tok.decode(comp, skip_special_tokens=True)
                    rew, why = check(text, p["numbers"], p["target"])
                    rollouts.append((pid, comp, rew, why, text, p))
                    ng += len(comp)
        gen_tok_s.append(ng / (time.time() - tg))

        # ── group-relative advantages ──
        adv = []
        signal = 0
        for g in range(prompts_per_step):
            rs = [r[2] for r in rollouts[g * group:(g + 1) * group]]
            mu, sd = statistics.mean(rs), statistics.pstdev(rs)
            signal += sd > 0
            adv += [(r - mu) / (sd + 1e-4) if sd > 0 else 0.0 for r in rs]

        # ── policy gradient: token-level, on-policy (ratio = 1, so no clipping needed) ──
        model.train()
        n_tok = sum(len(r[1]) for r, a in zip(rollouts, adv) if a != 0) or 1
        tt, nt = time.time(), 0
        for (pid, comp, *_), a in zip(rollouts, adv):
            if a == 0 or not comp:
                continue
            ids = torch.tensor([pid + comp], device=0)
            logits = model(input_ids=ids).logits[0, len(pid) - 1:-1].float()
            logp = torch.log_softmax(logits, -1).gather(1, ids[0, len(pid):, None]).squeeze(1)
            loss = -(a * logp.sum()) / n_tok
            loss.backward()
            nt += ids.shape[1]
            del logits, logp, loss
        if nt:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            train_tok_s.append(nt / (time.time() - tt))

        mean_r = statistics.mean(r[2] for r in rollouts)
        hist["mean reward"].append((step + 1, mean_r))
        hist["groups with signal"].append((step + 1, signal / prompts_per_step))
        lens.append((step + 1, statistics.mean(len(r[1]) for r in rollouts)))
        log.info(f"step {step + 1}/{steps} reward {mean_r:.3f} signal {signal}/{prompts_per_step} "
                 f"len {lens[-1][1]:.0f} gen {gen_tok_s[-1]:.0f} tok/s")

        # one group per step for the reel: the first prompt's G answers, best first
        g0 = sorted(range(group), key=lambda j: -rollouts[j][2])
        reel.append("".join(
            R.chat_card(rollouts[0][5]["prompt"] if n == 0 else "(same puzzle)", rollouts[j][4][-700:],
                        meta=f"reward {rollouts[j][2]:.0f} · {rollouts[j][3]} · "
                             f"{len(rollouts[j][1])} tokens · advantage {adv[j]:+.2f}",
                        width=460)
            for n, j in enumerate(g0[:3])))
        el = time.time() - t_all
        R.live(
            R.progress(f"step {step + 1}/{steps}, ~{el / (step + 1) * (steps - step - 1) / 60:.0f} min left "
                       f"(rollouts {gen_tok_s[-1]:.0f} tok/s)", (step + 1) / steps),
            R.row(R.line_chart(hist, "reward per step", "step", "fraction", ylim=(0, 1)),
                  R.line_chart({"mean completion tokens": lens}, "answer length", "step", "tokens")),
            R.slider(reel, [f"step {i + 1}" for i in range(len(reel))],
                     title="one group per step: three of its answers, best first"),
        )

    out_dir = "/tmp/adapter"
    model.save_pretrained(out_dir)
    adapter = await Dir.from_local(out_dir)

    first = statistics.mean(r for _, r in hist["mean reward"][:5])
    last = statistics.mean(r for _, r in hist["mean reward"][-5:])
    R.live(
        R.intro(
            f"{steps} GRPO steps, {prompts_per_step} puzzles x {group} answers each, "
            f"{(time.time() - t_all) / 60:.0f} min (load {load_s / 60:.1f} min). Mean reward on the "
            f"training puzzles went from <b>{first:.0%}</b> (first 5 steps) to <b>{last:.0%}</b> "
            f"(last 5). Rollouts ran at {statistics.median(gen_tok_s):.0f} tok/s in HF generate and "
            f"updates at {statistics.median(train_tok_s) if train_tok_s else 0:.0f} tok/s; "
            f"{_mem_avail_gib():.0f} GiB of the pool was free at the end."),
        R.row(R.line_chart(hist, "reward per step", "step", "fraction", ylim=(0, 1)),
              R.line_chart({"mean completion tokens": lens}, "answer length", "step", "tokens")),
        R.explain(
            how="Mean reward is the fraction of all sampled answers that solved their puzzle. "
                "'Groups with signal' is the fraction of puzzles whose answers disagreed, the only "
                "ones that produce a gradient.",
            notice="These are training puzzles, so this curve is optimistic; evaluate.py scores "
                   "held-out puzzles through vLLM."),
        R.slider(reel, [f"step {i + 1}" for i in range(len(reel))],
                 title="one group per step: three of its answers, best first"),
    )
    return adapter


# ── the pipeline ───────────────────────────────────────────────────────────────

@pipeline_env.task
async def rl(n_puzzles: int = 240, steps: int = 40, prompts_per_step: int = 4, group: int = 8,
             lr: float = 3e-5) -> Dir:
    """filter_learnable -> stop the vLLM server (one GPU) -> grpo. Returns the adapter."""
    data = await filter_learnable(n_puzzles=n_puzzles)
    await stop_server()
    await asyncio.sleep(30)  # let the pod release the GPU before the trainer schedules
    return await grpo(data, steps=steps, prompts_per_step=prompts_per_step, group=group, lr=lr)


if __name__ == "__main__":
    flyte.init_from_config()
    run = flyte.run(rl)
    print(run.url)
