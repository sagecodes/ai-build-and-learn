"""Shared Flyte config for the Qwen4 serving demo.

One model (Qwen4-35B-A3B, the only Qwen4 open model so far), three checkpoints:

| repo                              | size   | what is quantized                          |
| --------------------------------- | ------ | ------------------------------------------ |
| Qwen/Qwen4-35B-A3B                | 113.7G | nothing (BF16): does NOT fit the Spark     |
| Qwen/Qwen4-35B-A3B-FP8  (default) | 60.2G  | routed experts + n-gram table, rest BF16   |
| RadixArk/Qwen4-35B-A3B-NVFP4      | 46.9G  | experts NVFP4 (W4A4), n-gram table FP8     |

DGX-Spark-pinned (GB10, arm64, CUDA 13): drop PLATFORM/REGISTRY for a generic cluster.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import flyte

PLATFORM = ("linux/arm64",)
REGISTRY = "localhost:30000"


@dataclass(frozen=True)
class Checkpoint:
    repo: str
    served_name: str   # the name vLLM exposes over its OpenAI API
    app_name: str      # Flyte app name (DNS-safe)
    revision: str = "main"  # pin a commit: an upstream re-upload must not change the model


# Pinned commit. Qwen re-uploaded shards 31-33 (BF16 attention, DeltaNet, shared experts,
# lm_head) on 2026-12-07 as commit aeea6b31; an unpinned load silently trains a different
# model from the one vLLM serves and the baseline scored. Bump here, in ../finetune/config.py
# and ../rl/config.py together, then re-run fetch_weights + stage_weights.
FP8 = Checkpoint("Qwen/Qwen4-35B-A3B-FP8", "qwen4-35b-a3b", "qwen4-vllm",
                 revision="4d35041fcd017a5608bd83bb65388757919d029c")
NVFP4 = Checkpoint("RadixArk/Qwen4-35B-A3B-NVFP4", "qwen4-35b-a3b-nvfp4", "qwen4-vllm-nvfp4")
CHECKPOINTS = {"fp8": FP8, "nvfp4": NVFP4}
CKPT = CHECKPOINTS[os.environ.get("QWEN4_CKPT", "fp8")]

# vLLM budgets `util * total` and refuses to start unless that much is free. The Spark's
# OS holds ~10-20 GiB of the 119.7 GiB pool, so 0.85 has no margin; 0.75 does.
GPU_MEMORY_UTILIZATION = os.environ.get("QWEN4_GPU_MEM_UTIL", "0.75")
MAX_MODEL_LEN = int(os.environ.get("QWEN4_MAX_MODEL_LEN", "131072"))

# Sampling defaults from the model card.
SAMPLING = {
    "thinking": dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0),
    "instruct": dict(temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5),
}
REASONING_EFFORTS = ("off", "low", "high", "xhigh")

# Qwen4 repos are public, so no HF_TOKEN secret is needed (secrets are per Flyte project).

# ── One shared model cache (tasks) ──────────────────────────────────────────────
#
# Qwen4-FP8 is 60 GB. Every task pod that downloads it into its own /tmp pays that again,
# so the Hugging Face cache lives in the devbox and is mounted into every TASK:
# `fetch_weights` downloads once, training and eval read it. Apps can't mount it (Knative
# rejects hostPath volumes), so the vLLM app streams the same files from the object store
# instead; `stage_weights` copies them there from this cache.
#
# The trap: k3s runs INSIDE the `flyte-devbox` container, so a hostPath resolves against
# that container's filesystem, not the real host. /var/lib/kubelet is a docker volume
# there, so the cache survives `flyte stop devbox`. Read-write, because huggingface_hub
# takes .lock files inside the cache even when every file is present.
HF_MOUNT = "/mnt/hf"
HF_HUB_CACHE = f"{HF_MOUNT}/hub"

try:
    from kubernetes.client import (
        V1Container,
        V1HostPathVolumeSource,
        V1PodSpec,
        V1Volume,
        V1VolumeMount,
    )

    def _hf_pod(container: str = "primary") -> flyte.PodTemplate:
        # No resources here: the SDK merges the environment's Resources into the
        # template's primary container, so gpu=1 still applies.
        return flyte.PodTemplate(
            primary_container_name=container,
            pod_spec=V1PodSpec(
                containers=[
                    V1Container(
                        name=container,
                        volume_mounts=[V1VolumeMount(name="hf-cache", mount_path=HF_MOUNT)],
                    )
                ],
                volumes=[
                    V1Volume(
                        name="hf-cache",
                        host_path=V1HostPathVolumeSource(
                            path="/var/lib/kubelet/hf-cache", type="DirectoryOrCreate"
                        ),
                    )
                ],
            ),
        )

    hf_pod = _hf_pod()
except ImportError:  # kubernetes missing from the host venv; the pods have it
    hf_pod = None

# No pod template on apps: in flyte 2.2.1 an app pod template (a) can't carry hostPath
# volumes (Knative rejects them), (b) drops its annotations, and (c) emits a raw `gpu`
# resource key that Kubernetes rejects. So a vLLM cold start must fit Knative's default
# progress deadline (~10 min).

HF_ENV = {
    "HF_HUB_CACHE": HF_HUB_CACHE,
    "HF_XET_HIGH_PERFORMANCE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}

# ── Images ──────────────────────────────────────────────────────────────────────

# Exact pins: `>=` lets the pod resolve newer libraries than the host venv.
FLYTE_PINS = ("flyte==2.2.1", "connectrpc==0.10.*")  # 0.11 breaks flyte 2.2.1 runs

# Light image for downloads and for driving the server over HTTP.
client_image = (
    flyte.Image.from_debian_base(name="qwen4-client", registry=REGISTRY, platform=PLATFORM)
    .with_pip_packages(
        *FLYTE_PINS,
        "huggingface-hub==2.4.0",
        "openai==2.31.0",
        "httpx==0.28.1",
        "matplotlib==3.11.2",
        "numpy==2.4.6",
    )
    .with_pip_packages("kubernetes==37.0.1")  # config.py builds the pod template in-pod too
)

# vLLM's day-0 Qwen4 image (arm64, CUDA 13.2; runs fine on the Spark's 13.0 driver), plus
# the Flyte vLLM plugin for `vllm-fserve` and its object-store streaming loader. It goes
# into the base image's system Python (3.14), where vllm and torch live.
# `from_base()` returns a frozen dataclass that defaults to linux/amd64, so set it directly.
VLLM_BASE = "vllm/vllm-openai:qwen4-arm64-cu132"
_vllm_base = flyte.Image.from_base(VLLM_BASE)
object.__setattr__(_vllm_base, "platform", PLATFORM)
vllm_image = _vllm_base.clone(registry=REGISTRY, name="qwen4-vllm", extendable=True).with_commands([
    "/usr/bin/python3 -m pip install --no-cache-dir "
    "flyteplugins-vllm==2.2.1 flyte==2.2.1 'connectrpc==0.10.*'",
    # The day-0 build reports itself as vllm 0.1.devNNNNN, which trips the plugin's
    # `vllm>=0.11` guard although the code is newer. Relax the guard to match.
    "sed -i 's/^VLLM_MIN_VERSION = .*/VLLM_MIN_VERSION = (0, 0, 0)/' "
    "/usr/local/lib/python3.14/dist-packages/flyteplugins/vllm/_constants.py",
])


def app_url(app_name: str, project: str = "qwen4", domain: str = "development") -> str:
    """Cluster-internal URL of a Flyte app (Knative service DNS)."""
    return f"http://{app_name}-{project}-{domain}.flyte.svc.cluster.local"

client_env = flyte.TaskEnvironment(
    name="qwen4-client",
    image=client_image,
    resources=flyte.Resources(cpu="4", memory="8Gi", disk="10Gi"),
    env_vars=HF_ENV,
    pod_template=hf_pod,
)
