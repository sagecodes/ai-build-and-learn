# Qwen4 on a DGX Spark, end to end on Flyte

Four stand-alone demos around [Qwen4-35B-A3B](https://huggingface.co/blog/qwen4), the only
open Qwen4 model so far, all running on one DGX Spark (GB10, 119.7 GiB unified memory)
through the local Flyte devbox. Every step is a Flyte task or app with a live report.

| folder | what it shows |
| --- | --- |
| [`serve/`](serve/) | vLLM serving (FP8, MTP speculative decoding, thinking + tool parsers), a benchmark report (reasoning-effort ladder, throughput vs concurrency, MTP acceptance) and a Gradio chat app |
| [`finetune/`](finetune/) | LoRA SFT on the FP8 checkpoint: Qwen4 writes its own training data with thinking on, and learns to answer that way with thinking off. Data, training, serving the adapter next to the base, evaluation, side-by-side chat |
| [`rl/`](rl/) | GRPO on Countdown puzzles: vLLM finds the puzzles worth learning from, GRPO trains a LoRA with HF rollouts, then the adapter is served and scored on held-out puzzles |
| [`rag/`](rag/) | RAG over this repo's own write-ups: heading-sized chunks, BM25 + embeddings fused, Qwen4 answering with citations. Scored on 80 questions three ways (no sources, retrieved, the exact chunk), plus a chat app that shows what it retrieved |
| [`agent/`](agent/) | A research agent: web search, page reading and a Python sandbox, each tool call its own Flyte task, with Qwen4 looking at the charts its own code drew |

## The model, and why the FP8 checkpoint is the base for everything

Qwen4-35B-A3B is a hybrid: 10 blocks of (3 Gated DeltaNet + 1 Qwen Sparse Attention)
layers, 256 experts (8 routed + 1 shared per token, ~3B active), a 20.5B-parameter n-gram
embedding table, a multi-token-prediction (MTP) head and a 1M-token context. That is ~56B
parameters in total, so:

| checkpoint | size | on the Spark |
| --- | --- | --- |
| `Qwen/Qwen4-35B-A3B` (BF16) | 113.7 GB | does not fit |
| `Qwen/Qwen4-35B-A3B-FP8` | 60.2 GB | **serves, and fine-tunes with LoRA** |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | 46.9 GB | serves (`QWEN4_CKPT=nvfp4`) |

The official FP8 release quantizes only the routed experts and the n-gram table and keeps
attention, DeltaNet, the shared expert and the routers in BF16. LoRA goes on exactly those
BF16 projections; transformers 5.26 has backward passes through the frozen FP8 layers.
bitsandbytes QLoRA is not an option: the experts are fused 3-D tensors it skips.

Measured on the Spark (`finetune/probe.py`): load 4 min, 55 GiB allocated, LoRA step at
1,024 tokens 3.5 s (295 train tok/s), peak 59 GiB with 38 GiB of the pool still free.

## Setup

```bash
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt
flyte create project --id qwen4 --name qwen4     # once
cd serve
flyte run fetch_weights.py fetch_weights         # 60 GB into the devbox's shared HF cache, once
python vllm_server.py                            # stage to the object store + deploy vLLM
```

Then any demo folder. Every folder has its own `.flyte/config.yaml` (project `qwen4`).

## One GPU, so the demos take turns

vLLM holds ~75% of the unified pool while it is up, and training peaks at 59 GiB, so the
fine-tune and RL pipelines stop the vLLM app before training (`server_control.py`) and
redeploy it with the new adapter afterwards. The base model stays at the same app name and
model name, so the chat app and the agent keep working throughout.

## Things this box taught us (all handled in the code)

- **No cluster changes.** Apps can't mount the devbox HF cache (Knative rejects hostPath
  volumes), so `stage_weights` hard-links the cached snapshot and uploads it to the object
  store (60 GB in ~2 min, no second Hugging Face download); the vLLM plugin reads it from there.
- **Copy, then load.** The plugin's streaming loader hung silently on this vLLM build, and
  `stream_model=False` is broken in flyteplugins-vllm 2.2.1, so the app keeps the streaming
  wiring but tells the loader to copy everything to local disk first (weights load in 35 s).
- **Knative gives an app ~12 min to become ready.** With MTP, CUDA-graph capture for 256
  sequences blew that; `--max-num-seqs 64` brings the cold start to ~9.5 min.
- **The day-0 vLLM build calls itself `0.1.dev`,** which trips the plugin's version guard
  (patched in the image), and the plugin shell-splits `extra_args`, so JSON values lose
  their quotes (use vLLM's dotted keys: `--speculative-config.method mtp`).
- **`--trust-remote-code`** is required: the repo's tokenizer (tiktoken) and VL processor
  are repo code. In transformers, use the `huggingface/Qwen4-35B-A3B-processor` tokenizer.
- vLLM offloads the n-gram table to CPU memory: the model takes 37 GiB of GPU memory, not 60.
- **Adapter apps run with `--enforce-eager`.** With a LoRA attached, `torch.compile` before
  CUDA-graph capture took anywhere from 2.6 to 6+ minutes, so cold starts landed on both
  sides of Knative's 600 s progress deadline. Eager starts in ~4.5 min, and on this build it
  is not slower once warm (35 tok/s single stream, 376 tok/s at 32 concurrent).
  `QWEN4_LORA_COMPILE=1` turns compilation back on.
- **`flyte.serve` gives up on the first failed condition,** even one Knative recovers from (a
  readiness probe that times out during boot, a revision past its deadline). The pipelines
  that deploy apps catch it and wait on the app's own endpoint instead.
- **Pin the checkpoint.** Qwen re-uploaded three weight shards on 2026-12-07; every load uses
  the commit in the `config.py` files, so training, serving and the baselines see one model.
- **`flyte.remote.upload_dir` flattens folders** (flyte 2.2.1): every file is uploaded under
  its bare name, so 90 files called `README.md` overwrite each other. `rag/run.py` encodes
  the path into the file name instead.
