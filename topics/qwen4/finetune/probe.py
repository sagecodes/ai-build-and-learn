"""Feasibility probe: can the Spark fine-tune Qwen4-35B-A3B at all?

Answers, with measurements, the questions every later step depends on:
  1. Does the FP8 checkpoint load onto GB10, and how much of the pool does it take?
  2. Does generation work, and how fast is it in plain transformers?
  3. Does a LoRA forward + backward run through the frozen FP8 experts, and at what
     peak memory and step time for a given sequence length?

    flyte run probe.py probe
    flyte run probe.py probe --seq_len 2048
"""

from __future__ import annotations

import gc
import json
import logging
import time

import flyte

from config import BASE_REPO, BASE_REVISION, gpu_env

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

PROCESSOR_REPO = "huggingface/Qwen4-35B-A3B-processor"

# BF16 projections only (the FP8 checkpoint keeps these in BF16; experts are FP8).
LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",                   # Qwen Sparse Attention
    "in_proj_qkv", "in_proj_z", "out_proj",                   # Gated DeltaNet
    "shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj",
]


def _mem_avail_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 2**20
    return float("nan")


def _gib(x: int) -> float:
    return round(x / 2**30, 1)


@gpu_env.task
async def probe(seq_len: int = 1024, lora_r: int = 16, new_tokens: int = 128) -> str:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    out: dict = {"seq_len": seq_len}
    torch.cuda.set_per_process_memory_fraction(0.92)
    log.info(f"MemAvailable before load: {_mem_avail_gib():.1f} GiB")

    tok = AutoTokenizer.from_pretrained(PROCESSOR_REPO)

    t0 = time.time()
    # device_map straight to the GPU: on unified memory, load-then-.to() needs 2x.
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_REPO, revision=BASE_REVISION, dtype=torch.bfloat16, device_map={"": 0},
    )
    out["load_s"] = round(time.time() - t0, 1)
    out["alloc_after_load_gib"] = _gib(torch.cuda.memory_allocated())
    out["mem_available_after_load_gib"] = round(_mem_avail_gib(), 1)
    dtypes: dict[str, int] = {}
    for p in model.parameters():
        dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + p.numel()
    out["params_by_dtype_B"] = {k: round(v / 1e9, 2) for k, v in dtypes.items()}
    log.info(json.dumps(out))

    # ── 2. generation ────────────────────────────────────────────────────────
    model.eval()
    for effort in ("off", "high"):
        msgs = [{"role": "user", "content": "A bat and a ball cost $1.10 in total. The bat "
                 "costs $1.00 more than the ball. How much does the ball cost?"}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True, reasoning_effort=effort).to(0)
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=new_tokens, do_sample=False)
        dt = time.time() - t0
        n = gen.shape[1] - ids["input_ids"].shape[1]
        text = tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=False)
        out[f"gen_{effort}"] = {"tokens": n, "tok_per_s": round(n / dt, 1), "text": text[:400]}
        log.info(f"[{effort}] {n} tok in {dt:.1f}s: {text[:300]!r}")

    # ── 3. LoRA forward + backward ───────────────────────────────────────────
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0,
                     target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    out["lora_trainable_M"] = round(trainable / 1e6, 1)
    targeted = sorted({n.split(".lora_A")[0].rsplit(".", 1)[-1]
                       for n, _ in model.named_parameters() if "lora_A" in n})
    out["lora_module_kinds"] = targeted

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    x = torch.randint(1000, 100_000, (1, seq_len), device=0)
    torch.cuda.reset_peak_memory_stats()
    steps = []
    for i in range(3):
        torch.cuda.synchronize()
        t0 = time.time()
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        steps.append(round(time.time() - t0, 2))
        log.info(f"step {i}: loss {loss.item():.3f} in {steps[-1]}s, "
                 f"peak {_gib(torch.cuda.max_memory_allocated())} GiB")
    out["train_step_s"] = steps
    out["train_tokens_per_s"] = round(seq_len / min(steps), 1)
    out["peak_alloc_gib"] = _gib(torch.cuda.max_memory_allocated())
    out["mem_available_at_peak_gib"] = round(_mem_avail_gib(), 1)

    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    report = json.dumps(out, indent=1)
    log.info(report)
    return report


if __name__ == "__main__":
    flyte.init_from_config()
    run = flyte.run(probe)
    print(run.url)
