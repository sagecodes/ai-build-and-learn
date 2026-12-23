"""Qwen4-35B-A3B (FP8) as a vLLM app on the Union onebox: the brain for
topics/illustrated-agents (and anything else that wants an OpenAI-compatible Qwen4).

Onebox version of topics/qwen4/serve/vllm_server.py. Two differences:
- Weights: onebox's S3 can't hold objects over 2 GiB, so no stage_weights/RunOutput.
  vLLM loads the pinned commit straight from the shared HF cache (~/.cache/onebox-hf
  on the host -> /hf-cache in the container -> /mnt/hf in the pod). Fill it once with
  `hf download Qwen/Qwen4-35B-A3B-FP8 --revision <REV>` and HF_HUB_CACHE pointed there.
- Image: the onebox image builder (no devbox registry) and the host's SDK, 2.17.2.

    cd topics/union-onebox && uv run python qwen4-brain/vllm_server.py
"""

from __future__ import annotations

import pathlib
import sys

import flyte
import flyte.app
from flyteplugins.vllm import VLLMAppEnvironment

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "gemma4-chat"))
from hf_cache import HF_HOME, hf_cache_pod  # noqa: E402

REPO = "Qwen/Qwen4-35B-A3B-FP8"
# Same pin as topics/qwen4 (serve, finetune, rl): an upstream re-upload must not change
# the model under the agents.
REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
SERVED_NAME = "qwen4-35b-a3b"
APP_NAME = "qwen4-brain"
# 0.75 of the 119.7 GiB pool, as on the devbox (0.85 has no margin on GB10).
GPU_MEMORY_UTILIZATION = "0.75"
MAX_MODEL_LEN = 131072

# vLLM's day-0 Qwen4 build (arm64, CUDA 13.2, system Python 3.14). It reports itself as
# vllm 0.1.devNNNN, which trips the plugin's version guard although the code is newer.
_base = flyte.Image.from_base("vllm/vllm-openai:qwen4-arm64-cu132")
object.__setattr__(_base, "platform", ("linux/arm64",))  # from_base() defaults to amd64
image = _base.clone(name="qwen4-brain-vllm", extendable=True).with_commands([
    "/usr/bin/python3 -m pip install --no-cache-dir flyte==2.17.2 flyteplugins-vllm==2.17.2 kubernetes",
    "sed -i 's/^VLLM_MIN_VERSION = .*/VLLM_MIN_VERSION = (0, 0, 0)/' "
    "/usr/local/lib/python3.14/dist-packages/flyteplugins/vllm/_constants.py",
])

vllm_app = VLLMAppEnvironment(
    name=APP_NAME,
    image=image,
    model_hf_path=REPO,
    model_id=SERVED_NAME,
    port=8080,
    resources=flyte.Resources(cpu="8", memory="100Gi", gpu=1, disk="20Gi"),
    pod_template=hf_cache_pod,
    env_vars={
        "HF_HOME": HF_HOME,
        "HF_HUB_OFFLINE": "1",   # the cache is filled on the host; never fetch in the pod
        # --trust-remote-code copies the repo's tokenizer code into $HF_HOME/modules, and the
        # cache mount is read-only in app pods (OSError Errno 30 at tokenizer load).
        "HF_MODULES_CACHE": "/tmp/hf_modules",
        "VLLM_LOGGING_LEVEL": "INFO",
        "TOKENIZERS_PARALLELISM": "false",
    },
    requires_auth=False,
    scaling=flyte.app.Scaling(replicas=(0, 1), scaledown_after=3600),
    # Knative's queue-proxy kills a request at this timeout EVEN MID-STREAM (default 300s), and the
    # client sees a clean end of stream: a 32k-token reasoning answer under load takes ~30 min.
    # Values above 600s also need the onebox's Knative cap raised:
    #   kubectl -n onebox patch cm config-defaults --type merge -p '{"data":{"max-revision-timeout-seconds":"3600"}}'
    timeouts=flyte.app.Timeouts(request=3600),
    extra_args=[
        "--revision", REVISION,
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", GPU_MEMORY_UTILIZATION,
        # Thinking comes back as `reasoning_content`, tool calls as `tool_calls`.
        "--reasoning-parser", "qwen4",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen4",
        "--enable-prefix-caching",
        "--trust-remote-code",   # the repo's tokenizer and VL processor are repo code
        # CUDA-graph capture covers every batch size up to max-num-seqs; 64 is plenty
        # for one Spark and keeps the cold start short.
        "--max-num-seqs", "64",
        # MTP head: drafts 2 tokens, the main model verifies. Same outputs, faster.
        # Dotted keys, not JSON: the plugin shell-splits args, which strips quotes.
        "--speculative-config.method", "mtp",
        "--speculative-config.num_speculative_tokens", "2",
    ],
)


if __name__ == "__main__":
    flyte.init_from_config(root_dir=pathlib.Path(__file__).parent.parent)
    app = flyte.serve(vllm_app)
    print(f"vLLM app: {app.url}")
    print(f"  OpenAI base URL (host): {app.url}/v1   model: {SERVED_NAME}")
