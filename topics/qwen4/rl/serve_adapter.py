"""Serve the fine-tuned adapter next to the base model, from one vLLM process.

Redeploys the `qwen4-vllm` app (same name as ../serve, so every client keeps its URL)
with `--enable-lora`: the request's `model` field picks the weights.

    model="qwen4-35b-a3b"        base Qwen4
    model="qwen4-35b-a3b-grpo"   base + the LoRA adapter from a `grpo` run

The base weights come from the newest `stage_weights` run of ../serve (it uploads the
devbox's cached FP8 checkpoint to the object store; run ../serve/vllm_server.py once
first). The adapter is the output of a `finetune` (or `grpo`) run; the app's `fserve`
wrapper downloads it to local disk before vLLM starts, because vLLM loads LoRA adapters
from a path.

    python serve_adapter.py <grpo-run-name>
    python serve_adapter.py <run> --also qwen4-35b-a3b-sft <finetune-run>   # both adapters

Settings that are not arbitrary, all learned on this box (see ../serve/vllm_server.py):
copy-then-load instead of streaming, `--max-num-seqs 64` so the cold start fits Knative's
~12 min progress deadline, MTP through dotted keys, and `--trust-remote-code` for the
repo's tokenizer and processor.
"""

from __future__ import annotations

import argparse
import os

import flyte
import flyte.app
from flyteplugins.vllm import VLLMAppEnvironment

from config import ADAPTER_NAME, PLATFORM, REGISTRY, SERVED_NAME, VLLM_APP

STAGE_TASK = "qwen4-client.stage_weights"
ADAPTER_MOUNT = "/root/adapters"
MAX_LORA_RANK = 16

_base = flyte.Image.from_base("vllm/vllm-openai:qwen4-arm64-cu132")
object.__setattr__(_base, "platform", PLATFORM)
vllm_image = _base.clone(registry=REGISTRY, name="qwen4-vllm", extendable=True).with_commands([
    "/usr/bin/python3 -m pip install --no-cache-dir "
    "flyteplugins-vllm==2.2.1 flyte==2.2.1 'connectrpc==0.10.*'",
    # The day-0 build reports itself as vllm 0.1.devNNNNN, tripping the plugin's guard.
    "sed -i 's/^VLLM_MIN_VERSION = .*/VLLM_MIN_VERSION = (0, 0, 0)/' "
    "/usr/local/lib/python3.14/dist-packages/flyteplugins/vllm/_constants.py",
])


def lora_app(adapters: dict[str, str], base_run: str | None = None, mtp: bool = True,
             max_model_len: int = 131072) -> VLLMAppEnvironment:
    """vLLM with the base model plus `adapters` ({served name: run that produced it})."""
    args = [
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", os.environ.get("QWEN4_GPU_MEM_UTIL", "0.75"),
        "--reasoning-parser", "qwen4",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen4",
        "--enable-prefix-caching",
        "--trust-remote-code",
        # CUDA graphs are captured for every batch size up to this, and with LoRA once more
        # for the LoRA path: 64 took the LoRA cold start past Knative's 600 s deadline
        # (2026-12-07). Evaluation sends 32 requests at a time, so 32 costs nothing.
        "--max-num-seqs", "32" if adapters else "64",
        # Text-only demos: skip the vision tower and its startup profiling pass (a max-size
        # image through the encoder, ~2.5 min), which pushed a LoRA cold start that had
        # taken 386 s past the 600 s deadline (2026-12-07). The chat app takes no images then.
        "--language-model-only",
        # Skip torch.compile + CUDA-graph capture when serving adapters: that phase is
        # single-threaded and took 2.6 to 6+ min run to run, so LoRA cold starts landed
        # anywhere from 386 s to past the 600 s deadline (2026-12-08). Eager decodes slower;
        # these apps run evals and a chat, and ../serve keeps compilation for benchmarks.
        *([] if os.environ.get("QWEN4_LORA_COMPILE") else ["--enforce-eager"]),
        "--enable-lora", "--max-lora-rank", str(MAX_LORA_RANK), "--max-loras", str(len(adapters)),
        "--lora-modules", *[f"{n}={ADAPTER_MOUNT}/{n}" for n in adapters],
    ]
    if mtp:
        args += ["--speculative-config.method", "mtp",
                 "--speculative-config.num_speculative_tokens", "2"]

    app = VLLMAppEnvironment(
        name=VLLM_APP,
        image=vllm_image,
        model_hf_path="Qwen/Qwen4-35B-A3B-FP8",  # placeholder, replaced just below
        model_id=SERVED_NAME,
        port=8080,
        resources=flyte.Resources(cpu="8", memory="100Gi", gpu=1, disk="90Gi"),
        stream_model=True,
        env_vars={"VLLM_LOGGING_LEVEL": "INFO", "TOKENIZERS_PARALLELISM": "false"},
        requires_auth=False,
        scaling=flyte.app.Scaling(replicas=(0, 1), scaledown_after=3600),
        extra_args=args,
    )
    base = (flyte.app.RunOutput(type="directory", run_name=base_run) if base_run
            else flyte.app.RunOutput(type="directory", task_name=STAGE_TASK))
    app = app.clone_with(name=app.name, model_path=base, model_hf_path=None)
    # Copy-then-load: the plugin's streaming loader hung on this vLLM build.
    app.env_vars["FLYTE_MODEL_LOADER_STREAM_SAFETENSORS"] = "false"
    i = app.args.index("--load-format")
    del app.args[i:i + 2]
    # One extra parameter per adapter: fserve downloads it to the mount before vLLM starts.
    for n, run in adapters.items():
        app.parameters.append(flyte.app.Parameter(
            name=f"adapter_{n.replace('-', '_')}",
            value=flyte.app.RunOutput(type="directory", run_name=run),
            download=True, mount=f"{ADAPTER_MOUNT}/{n}"))
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run whose output is the adapter (a grpo or finetune run)")
    ap.add_argument("--name", default=ADAPTER_NAME, help="served name of the adapter")
    ap.add_argument("--also", nargs=2, action="append", metavar=("NAME", "RUN"), default=[],
                    help="serve another adapter too (e.g. the RL one)")
    ap.add_argument("--base-run", default=os.environ.get("QWEN4_STAGE_RUN"),
                    help="stage_weights run (default: the newest one)")
    ap.add_argument("--no-mtp", action="store_true")
    a = ap.parse_args()

    flyte.init_from_config()
    adapters = {a.name: a.run, **{n: r for n, r in a.also}}
    app = flyte.serve(lora_app(adapters, base_run=a.base_run, mtp=not a.no_mtp))
    print(f"vLLM app: {app.url}")
    print(f"  models: {SERVED_NAME} (base), {', '.join(adapters)} (LoRA)")
