"""Fine-tune Qwen4-35B-A3B to answer like it already thought: self-distillation into "off".

Qwen4 thinks before it answers, and after thinking it writes a clean, structured
solution. With reasoning turned off it skips the thinking and just starts writing,
which on hard problems rambles and goes wrong. The idea of this demo:

    teacher = Qwen4 at reasoning_effort="low"   (thinks, then writes a tidy solution)
    student = Qwen4 at reasoning_effort="off"   (no thinking tokens at all)
    data    = the teacher's VISIBLE solutions on MATH train problems, kept only when the
              boxed answer is right
    method  = LoRA on the BF16 projections of the FP8 checkpoint (see config.py)

So the student is trained on writeups that were produced with thinking, but has to
produce them without. Same weights, same server, no thinking tokens at inference.

End to end on Flyte:

    finetune (this file)  generate_data -> stop vLLM -> train  => LoRA adapter (a Dir)
    serve_adapter.py      redeploy vLLM with the base model + the adapter side by side
    evaluate.py           MATH-500: base off vs base low vs fine-tuned off, in a report
    chat_app.py           Gradio, every message to both models side by side

    python run.py                                # all of the above, in order
    flyte run pipeline.py finetune --n_prompts 40 --max_steps 4   # smoke test
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import random
import statistics
import time

import flyte
from flyte.io import Dir, File

import report as R
from config import (
    ADAPTER_NAME,
    BASE_REPO,
    BASE_REVISION,
    DEFAULT_LR,
    HF_MOUNT,
    MODEL_NAMES,
    LORA_TARGETS,
    PROCESSOR_REPO,
    SERVED_NAME,
    VLLM_URL,
    client_env,
    gpu_env,
)
from chat_app import chat_env, deploy_chat
from emotion import CHAT_TEMPLATE, EMOTION_NAME, emotion_data, emotion_env, eval_emotion_base, evaluate_emotion
from evaluate import eval_base, eval_env, evaluate
from mathdata import INSTRUCTION, solve_all, train_problems, wait_ready
from serve_adapter import deploy_model
from server_control import start_server, stop_server

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

pipeline_env = client_env.clone_with(name="qwen4-ft-pipeline",
                                     depends_on=[client_env, gpu_env, eval_env, chat_env, emotion_env])


# ── 1. data: the served model writes its own training set ──────────────────────

@client_env.task(report=True, cache="auto")
async def generate_data(
    n_prompts: int = 800,
    teacher_effort: str = "low",
    max_tokens: int = 16000,
    max_answer_chars: int = 5000,
    concurrency: int = 48,
    seed: int = 0,
) -> File:
    """Solve MATH train problems with the served model thinking; keep the right ones."""
    R.set_live_title("<h2>Step 1: Qwen4 writes its own training data</h2>")
    await start_server()  # no-op when it's already up
    R.live(R.progress("waiting for the vLLM server", 0.0))
    await wait_ready(VLLM_URL)

    rows = train_problems(n_prompts, seed=seed)
    t0 = time.time()

    def on_done(i: int, n: int):
        if n % 8 == 0 or n == len(rows):
            el = time.time() - t0
            eta = el / n * (len(rows) - n)
            R.live(R.progress(f"{n}/{len(rows)} solved at effort={teacher_effort}, "
                              f"{el / 60:.0f} min elapsed, ~{eta / 60:.0f} min left", n / len(rows)))

    res = await solve_all(VLLM_URL, SERVED_NAME, rows, teacher_effort, max_tokens, concurrency, on_done)
    elapsed = time.time() - t0

    kept, why = [], {"wrong answer": 0, "hit max_tokens": 0, "answer too long": 0, "error": 0}
    for r in res:
        if r.get("error"):
            why["error"] += 1
        elif r["truncated"]:
            why["hit max_tokens"] += 1
        elif not r["correct"]:
            why["wrong answer"] += 1
        elif len(r["content"]) > max_answer_chars:
            why["answer too long"] += 1
        else:
            kept.append({"problem": r["problem"], "solution": r["content"], "answer": r["answer"],
                         "level": r["level"], "subject": r["subject"],
                         "teacher_thinking_chars": len(r["reasoning"]),
                         "teacher_tokens": r["tokens"]})

    path = "/tmp/sft.jsonl"
    with open(path, "w") as f:
        for k in kept:
            f.write(json.dumps(k) + "\n")

    acc = sum(r["correct"] for r in res) / len(res)
    toks = sum(r["tokens"] for r in res)
    think = statistics.median(k["teacher_thinking_chars"] for k in kept) if kept else 0
    sol = statistics.median(len(k["solution"]) for k in kept) if kept else 0
    by_level = {}
    for r in res:
        by_level.setdefault(r["level"], []).append(r["correct"])

    cards = "".join(
        R.chat_card(k["problem"], k["solution"], title=f"level {k['level']} · {k['subject']}",
                    meta=f"teacher thought for {k['teacher_thinking_chars']:,} chars first; "
                         f"only this visible answer is trained on", width=520)
        for k in random.Random(1).sample(kept, min(3, len(kept))))
    R.live(
        R.intro(
            f"The served model solved <b>{len(res)}</b> MATH train problems (levels 3 to 5) at "
            f"<code>reasoning_effort=\"{teacher_effort}\"</code> and got <b>{acc:.0%}</b> right, "
            f"generating {toks:,} tokens in {elapsed / 60:.0f} min "
            f"({toks / elapsed:,.0f} tok/s across {concurrency} concurrent requests). "
            f"<b>{len(kept)}</b> examples survive the filters and become the training set."),
        R.row(
            R.bars([(f"level {k}", sum(v) / len(v)) for k, v in sorted(by_level.items())],
                   "teacher accuracy by level", fmt="{:.0%}"),
            R.bars([(k, float(v)) for k, v in why.items()] + [("kept", float(len(kept)))],
                   "what happened to each problem", fmt="{:.0f}"),
        ),
        R.explain(
            how="Each card is a problem and the teacher's visible answer, which is exactly what "
                "the student is trained to produce. The thinking that came before it is thrown away.",
            notice=f"The thinking is the expensive part: a median {think:,.0f} characters of it sits "
                   f"behind a median {sol:,.0f}-character answer. The student never sees it."),
        R.row(cards),
    )
    return await File.from_local(path)


# ── 2. training: LoRA on the FP8 base ──────────────────────────────────────────

def _ids(enc) -> list[int]:
    ids = enc["input_ids"] if isinstance(enc, dict) or hasattr(enc, "keys") else enc
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    return ids[0] if ids and isinstance(ids[0], list) else ids


def build_examples(tok, rows: list[dict], max_len: int) -> tuple[list[tuple[list[int], int]], str]:
    """(token ids, index where the answer starts) per row, in the "off" chat format."""
    out, mode = [], "template"
    for r in rows:
        # Math rows carry a problem (the instruction is appended); other tasks bring their prompt.
        user = [{"role": "user", "content": r.get("prompt") or r["problem"] + INSTRUCTION}]
        prompt = _ids(tok.apply_chat_template(user, add_generation_prompt=True, tokenize=True,
                                              return_dict=True, reasoning_effort="off"))
        full = _ids(tok.apply_chat_template(user + [{"role": "assistant", "content": r["solution"]}],
                                            tokenize=True, return_dict=True, reasoning_effort="off"))
        if full[:len(prompt)] != prompt:
            # The template rewrites history turns; build the target by hand instead.
            mode = "manual"
            full = prompt + tok.encode(r["solution"], add_special_tokens=False) + [tok.eos_token_id]
        if len(full) <= max_len:
            out.append((full, len(prompt)))
    return out, mode


def _mem_avail_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 2**20
    return float("nan")


# ── full fine-tuning helpers ───────────────────────────────────────────────────

_FFT_SKIP = ("embed_tokens", "lm_head", "ngram", "engram", "mtp", "visual")


def _snapshot_dir() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(BASE_REPO, revision=BASE_REVISION, local_files_only=True)  # the devbox's shared cache


def select_fft_params(model) -> list:
    """Every BF16 language-model weight except embeddings, lm_head, MTP head, vision tower.

    The FP8 routed experts (33.0B) and n-gram table (20.5B) can't take gradient updates, and
    in BF16 they'd need 113 GB just to load, so they stay frozen. Each selected name must be
    a key in the checkpoint, so the trained tensors can be written back for vLLM.
    """
    import torch

    keys = set(json.load(open(os.path.join(_snapshot_dir(), "model.safetensors.index.json")))["weight_map"])
    named = []
    for n, p in model.named_parameters():
        p.requires_grad_(False)
        if p.dtype == torch.bfloat16 and "language_model" in n and not any(k in n for k in _FFT_SKIP):
            named.append((n, p))
    missing = [n for n, _ in named if n not in keys]
    if missing:
        raise RuntimeError(f"{len(missing)} trainable params have no checkpoint key, e.g. {missing[:3]}")
    for _, p in named:
        p.requires_grad_(True)
    log.info(f"fft: {len(named)} tensors, {sum(p.numel() for _, p in named) / 1e9:.2f}B params")
    return named


async def save_fft_checkpoint(trained: dict) -> Dir:
    """Write a full checkpoint: the base files with the trained tensors swapped in.

    Shards without a trained tensor are hard-linked from the cache; the rest are rewritten.
    Staged on the shared cache volume (the pod's own disk is too small for 60 GB), uploaded,
    then deleted so repeated runs don't fill the disk.
    """
    import shutil

    from safetensors import safe_open
    from safetensors.torch import save_file

    snap = _snapshot_dir()
    run = getattr(getattr(flyte.ctx(), "action", None), "run_name", None) or str(int(time.time()))
    out = os.path.join(HF_MOUNT, "staged", "fft", run)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    index = json.load(open(os.path.join(snap, "model.safetensors.index.json")))
    by_shard: dict[str, list[str]] = {}
    for k, f in index["weight_map"].items():
        by_shard.setdefault(f, []).append(k)
    rewritten = 0
    for f in sorted(os.listdir(snap)):
        src, dst = os.path.join(snap, f), os.path.join(out, f)
        if f.endswith(".safetensors") and any(k in trained for k in by_shard.get(f, [])):
            with safe_open(src, framework="pt") as fh:
                meta = fh.metadata() or {"format": "pt"}
                tensors = {k: trained[k] if k in trained else fh.get_tensor(k) for k in fh.keys()}
            save_file(tensors, dst, metadata=meta)
            rewritten += 1
            del tensors
        elif os.path.isfile(src):
            os.link(os.path.realpath(src), dst)  # same volume: free and instant
    log.info(f"fft checkpoint: rewrote {rewritten} shards, linked the rest -> {out}")
    result = await Dir.from_local(out)
    shutil.rmtree(out, ignore_errors=True)
    return result


@gpu_env.task(report=True)
async def train(
    data: File,
    method: str = "lora",
    epochs: int = 1,
    lr: float = 0.0,
    lora_r: int = 16,
    grad_accum: int = 8,
    micro_batch: int = 1,
    max_len: int = 2048,
    max_steps: int = 0,
    seed: int = 0,
    task: str = "math",
) -> Dir:
    """SFT on the teacher's answers (math) or the dataset's labels (emotion), prompt tokens masked.

    method="lora": LoRA adapters on the BF16 projections. Returns the adapter (~80 MB).
    method="fft":  every BF16 language-model weight trained in full (1.8B params), the FP8
                   experts and n-gram table frozen. Returns a full checkpoint (~60 GB).
    lr=0 picks the method's default (1e-4 LoRA, 1e-5 fft).
    """
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if method not in MODEL_NAMES:
        raise ValueError(f"method must be one of {list(MODEL_NAMES)}, got {method!r}")
    lr = lr or DEFAULT_LR[method]
    title = {"lora": "LoRA fine-tune on the FP8 base",
             "fft": "full fine-tune of every BF16 weight (FP8 experts frozen)"}[method]
    R.set_live_title(f"<h2>Step 2: {title}</h2>")
    R.live(R.progress("loading Qwen4-35B-A3B-FP8 (~4 min)", 0.0))
    torch.manual_seed(seed)
    torch.cuda.set_per_process_memory_fraction(0.92)

    local = await data.download()
    rows = [json.loads(line) for line in open(local)]
    tok = AutoTokenizer.from_pretrained(PROCESSOR_REPO)
    examples, mode = build_examples(tok, rows, max_len)
    log.info(f"{len(examples)}/{len(rows)} examples fit {max_len} tokens (target built by {mode})")
    sample_ids, sample_start = examples[0]
    target_preview = tok.decode(sample_ids[sample_start:])[:600]

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(BASE_REPO, revision=BASE_REVISION, dtype=torch.bfloat16,
                                                        device_map={"": 0})
    load_s = time.time() - t0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if method == "lora":
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(
            r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0, target_modules=LORA_TARGETS,
            task_type="CAUSAL_LM"))
        params = [p for p in model.parameters() if p.requires_grad]
        masters = params
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    else:
        named = select_fft_params(model)  # fails here, minutes in, if names don't match
        params = [p for _, p in named]
        # BF16 can't hold a 1e-5-sized update to a weight (8 mantissa bits), so the optimizer
        # steps fp32 master copies and the BF16 weights are refreshed from them.
        masters = [p.detach().float() for p in params]
        opt = torch.optim.AdamW(masters, lr=lr, weight_decay=0.0, foreach=False)
    n_trainable = sum(p.numel() for p in params)

    order = [i for _ in range(epochs) for i in random.Random(seed).sample(range(len(examples)), len(examples))]
    total = len(order) // grad_accum
    if max_steps:
        total = min(total, max_steps)
    warmup = max(1, total // 20)

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr * (step + 1) / warmup
        return lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    model.train()
    losses: list[tuple[float, float]] = []
    tok_seen, t_train = 0, time.time()
    torch.cuda.reset_peak_memory_stats()
    for step in range(total):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        step_loss = 0.0
        batch = [examples[order[step * grad_accum + k]] for k in range(grad_accum)]
        for c in range(0, grad_accum, micro_batch):
            # micro_batch > 1 pads a chunk on the right into one forward pass: every layer
            # (attention, DeltaNet recurrence, causal conv) only looks back, so real tokens
            # never see the padding, and padded positions carry no loss. For short examples
            # (one-word labels) this is most of the speed: a forward costs ~1.6 s at any length.
            chunk = batch[c:c + micro_batch]
            width = max(len(ids) for ids, _ in chunk)
            pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            x = torch.tensor([ids + [pad] * (width - len(ids)) for ids, _ in chunk], device=0)
            labels = x.clone()
            for j, (ids, start) in enumerate(chunk):
                labels[j, :start] = -100      # learn the answer, not the question
                labels[j, len(ids):] = -100   # nor the padding
            loss = model(input_ids=x, labels=labels).loss * len(chunk) / grad_accum
            loss.backward()
            step_loss += loss.item()
            tok_seen += sum(len(ids) for ids, _ in chunk)
        if method == "fft":
            unused = 0
            for m, p in zip(masters, params):
                if p.grad is None:  # not on the text path (AdamW skips params without grads)
                    m.grad, unused = None, unused + 1
                    continue
                m.grad = p.grad.float()
                p.grad = None
            if step == 0 and unused:
                log.info(f"fft: {unused} of {len(params)} tensors got no gradient (unused for text)")
        torch.nn.utils.clip_grad_norm_(masters, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if method == "fft":
            with torch.no_grad():
                for m, p in zip(masters, params):
                    p.copy_(m)
        losses.append((step + 1, step_loss))
        el = time.time() - t_train
        log.info(f"step {step + 1}/{total} loss {step_loss:.4f} lr {lr_at(step):.2e} "
                 f"{tok_seen / el:.0f} tok/s")
        if step % 2 == 0 or step == total - 1:
            R.live(
                R.progress(f"step {step + 1}/{total}, {tok_seen / el:.0f} train tok/s, "
                           f"~{el / (step + 1) * (total - step - 1) / 60:.0f} min left", (step + 1) / total),
                R.line_chart({"train loss": losses}, "training loss (answer tokens only)",
                             "optimizer step", "cross-entropy"),
            )
    train_s = time.time() - t_train
    peak = torch.cuda.max_memory_allocated() / 2**30

    if method == "lora":
        out_dir = "/tmp/adapter"
        model.save_pretrained(out_dir)
        result = await Dir.from_local(out_dir)
    else:
        R.live(R.progress("writing the full checkpoint (~60 GB) and uploading it", 1.0))
        import gc

        trained = {n: p.detach().to("cpu") for n, p in named}
        del model, opt, masters, params, named
        # Give the ~80 GB back before writing and uploading 60 GB: on unified memory the
        # caching allocator would otherwise keep holding it next to the object store's
        # growing upload buffers (this OOM'd the whole devbox once).
        gc.collect()
        torch.cuda.empty_cache()
        log.info(f"freed GPU memory, {_mem_avail_gib():.0f} GiB available before the save")
        result = await save_fft_checkpoint(trained)

    smooth = [(s, statistics.mean(v for _, v in losses[max(0, i - 9):i + 1])) for i, (s, _) in enumerate(losses)]
    R.live(
        R.intro(
            (f"Trained <b>{n_trainable / 1e6:.1f}M</b> LoRA parameters (rank {lora_r})"
             if method == "lora" else
             f"Trained <b>{n_trainable / 1e9:.2f}B</b> parameters in full: every attention, "
             f"Gated DeltaNet, shared-expert and router weight")
            + f" on <b>{len(examples)}</b> {'teacher answers' if task == 'math' else 'labelled examples'} for {total} optimizer steps "
            f"({grad_accum} sequences each, lr {lr:g}) in {train_s / 60:.0f} min. The 53.5B FP8 "
            f"expert and n-gram weights never moved. Load took {load_s / 60:.1f} min; peak GPU "
            f"allocation was {peak:.1f} GiB with {_mem_avail_gib():.0f} GiB of the pool still "
            f"free at the end."),
        R.line_chart({"per step": losses, "10-step mean": smooth},
                     "training loss (answer tokens only)", "optimizer step", "cross-entropy"),
        R.explain(
            how="Loss on the answer tokens only; the problem statement is masked out.",
            notice=(f"Throughput was {tok_seen / train_s:.0f} tokens/s. Loss falls fast because "
                    f"the target is text the same weights wrote: the student isn't learning new "
                    f"math, it's learning to write the post-thinking solution without the thinking."
                    if task == "math" else
                    f"Throughput was {tok_seen / train_s:.0f} tokens/s. The target is one label word, "
                    f"so the loss is the model's surprise at the annotators' choice: it falls as the "
                    f"model learns where this dataset draws the line between, say, joy and love.")),
        R.details("what one training target looks like (decoded tokens)", R.text(target_preview)),
        R.details("how the target was built",
                  R.text(f"chat format: reasoning_effort=off, built by {mode}\n"
                         + (f"LoRA targets: {', '.join(LORA_TARGETS)}" if method == "lora" else
                            "fft: all BF16 language-model weights except embeddings, lm_head, "
                            "MTP head and vision tower"))),
    )
    return result


# ── the pipeline ───────────────────────────────────────────────────────────────

@pipeline_env.task
async def finetune(
    method: str = "lora",
    n_prompts: int = 800,
    teacher_effort: str = "low",
    epochs: int = 1,
    lr: float = 0.0,
    lora_r: int = 16,
    max_steps: int = 0,
    eval_n: int = 250,
) -> Dir:
    """The whole demo as one run: data -> baseline -> train -> serve -> evaluate -> chat.

    method: "lora" (adapter, served next to the base) or "fft" (every BF16 weight, served
    as a full checkpoint). One GPU, so the steps take turns: vLLM writes the data and scores
    the base model, steps aside for the trainer, then comes back serving the result.
    Data and baseline are cached, so `--method fft` after a LoRA run skips straight to training.
    """
    data = await generate_data(n_prompts=n_prompts, teacher_effort=teacher_effort)
    baseline = await eval_base(n=eval_n) if eval_n else None
    await stop_server()
    await asyncio.sleep(30)  # let the pod release the GPU before the trainer schedules
    model = await train(data, method=method, epochs=epochs, lr=lr, lora_r=lora_r,
                        max_steps=max_steps)
    name = await deploy_model(model, method=method)
    if eval_n:
        await evaluate(n=eval_n, model=name, method=method, baseline=baseline)
    log.info(f"chat UI: {await deploy_chat(name, method=method)}")
    return model



@pipeline_env.task
async def finetune_emotion(
    n_train: int = 4000,
    epochs: int = 1,
    lr: float = 0.0,
    lora_r: int = 16,
    max_steps: int = 0,
    eval_n: int = 2000,
) -> Dir:
    """Emotion classification as one run: data -> baseline -> LoRA -> serve -> evaluate -> chat.

    The case where fine-tuning beats prompting: the labels follow the annotators' conventions,
    which a prompt (even a few-shot one) can't convey. See emotion.py.
    """
    data = await emotion_data(n_train=n_train)
    baseline = await eval_emotion_base(n=eval_n) if eval_n else None
    await stop_server()
    await asyncio.sleep(30)  # let the pod release the GPU before the trainer schedules
    model = await train(data, method="lora", epochs=epochs, lr=lr, lora_r=lora_r,
                        max_steps=max_steps, micro_batch=8, task="emotion")
    name = await deploy_model(model, method="lora", name=EMOTION_NAME)
    if eval_n:
        await evaluate_emotion(n=eval_n, model=name, baseline=baseline)
    log.info("chat UI: " + await deploy_chat(
        name, method="lora", app_name="qwen4-emotion-chat",
        title="Emotion classifier: base Qwen4 vs the fine-tuned adapter (type a tweet)",
        template=CHAT_TEMPLATE))
    return model


if __name__ == "__main__":
    flyte.init_from_config()
    run = flyte.run(finetune)
    print(run.url)
