"""Serve Qwen4-35B-A3B with vLLM as a Flyte app (OpenAI-compatible API on port 8080).

Same pattern as the gemma4 demo: the Flyte vLLM plugin serves a checkpoint that lives in
the object store. The weights get there via `stage_weights`, which uploads the copy
already in the devbox's HF cache (run `fetch_weights.py` once first).

    python vllm_server.py                 # FP8, MTP speculative decoding on
    QWEN4_MTP=0 python vllm_server.py     # plain decoding, for the benchmark A/B
    QWEN4_CKPT=nvfp4 python vllm_server.py
    QWEN4_STAGE_RUN=<run> python vllm_server.py   # reuse a known staging run

The other demos import `make_vllm_app` to serve their own fine-tuned checkpoints.
"""

from __future__ import annotations

import os

import flyte
import flyte.app
from flyteplugins.vllm import VLLMAppEnvironment

from config import (
    CKPT,
    GPU_MEMORY_UTILIZATION,
    MAX_MODEL_LEN,
    app_url,
    vllm_image,
)
from fetch_weights import stage_weights

PORT = 8080


def make_vllm_app(
    name: str,
    served_name: str,
    *,
    mtp: bool = True,
    extra_args: list[str] | None = None,
    min_replicas: int = 0,
) -> VLLMAppEnvironment:
    """A vLLM OpenAI server. Bind the weights at deploy time with `with_weights()`."""
    args = [
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", GPU_MEMORY_UTILIZATION,
        # Qwen4's thinking comes back in `reasoning_content`, tool calls as `tool_calls`.
        "--reasoning-parser", "qwen4",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen4",
        "--enable-prefix-caching",
        # The official repo's tokenizer (tiktoken) and VL processor are repo code, not
        # transformers classes, so vLLM must be allowed to import them.
        "--trust-remote-code",
        # CUDA-graph capture covers every batch size up to max-num-seqs (default 256), and
        # with MTP that capture was most of a 12.7 min cold start, which tripped Knative's
        # progress deadline. One Spark never runs 256 sequences; the benchmark tops out at 64.
        "--max-num-seqs", "64",
    ]
    if mtp:
        # Qwen4 ships a 1-layer multi-token-prediction head: it drafts tokens that the
        # main model verifies in one pass. Same outputs, fewer forward passes.
        # Dotted keys, not a JSON blob: the plugin shell-splits args, which strips quotes.
        args += ["--speculative-config.method", "mtp",
                 "--speculative-config.num_speculative_tokens", "2"]
    args += extra_args or []

    return VLLMAppEnvironment(
        name=name,
        image=vllm_image,
        model_hf_path=CKPT.repo,  # placeholder; with_weights() swaps in the staged copy
        model_id=served_name,
        port=PORT,
        # disk: the checkpoint is copied into the pod before vLLM loads it.
        resources=flyte.Resources(cpu="8", memory="100Gi", gpu=1, disk="90Gi"),
        stream_model=True,  # with_weights() turns this into copy-then-load
        env_vars={"VLLM_LOGGING_LEVEL": "INFO", "TOKENIZERS_PARALLELISM": "false"},
        requires_auth=False,
        scaling=flyte.app.Scaling(
            replicas=(min_replicas, 1),
            # A cold start streams 60 GB and builds CUDA graphs: minutes, so idle for long.
            scaledown_after=3600,
        ),
        extra_args=args,
    )


def with_weights(app: VLLMAppEnvironment, run_name: str) -> VLLMAppEnvironment:
    """Point `app` at the Dir a staging run produced, loaded by copy-then-load.

    The plugin's streaming loader (safetensors straight from the object store to the GPU)
    hung silently on this dev vLLM build, and flyteplugins-vllm 2.2.1's `stream_model=False`
    crashes (its shim prefetches from an unset path). So keep the streaming wiring but
    tell the shim not to skip safetensors: it copies the whole checkpoint to local disk,
    then vLLM loads it with its normal loader.
    """
    out = app.clone_with(
        name=app.name,
        model_path=flyte.app.RunOutput(type="directory", run_name=run_name),
        model_hf_path=None,
    )
    out.env_vars["FLYTE_MODEL_LOADER_STREAM_SAFETENSORS"] = "false"
    i = out.args.index("--load-format")
    del out.args[i:i + 2]
    return out


MTP = os.environ.get("QWEN4_MTP", "1") != "0"
vllm_app = make_vllm_app(
    CKPT.app_name if MTP else f"{CKPT.app_name}-nomtp",
    CKPT.served_name,
    mtp=MTP,
)
VLLM_URL = app_url(vllm_app.name)


if __name__ == "__main__":
    flyte.init_from_config()

    if run_name := os.environ.get("QWEN4_STAGE_RUN"):
        print(f"Reusing staged weights from run {run_name}")
    else:
        print(f"Staging {CKPT.repo} into the object store (cached after the first time)...")
        run = flyte.run(stage_weights, repo=CKPT.repo, revision=CKPT.revision)
        print(f"  {run.url}")
        run.wait()
        run_name = run.name

    app = flyte.serve(with_weights(vllm_app, run_name))
    print(f"vLLM app: {app.url}")
    print(f"  OpenAI base URL (in-cluster): {VLLM_URL}/v1")
    print(f"  OpenAI base URL (host):       http://{vllm_app.name}-qwen4-development.localhost:30081/v1")
    print(f"  model name: {CKPT.served_name}")
