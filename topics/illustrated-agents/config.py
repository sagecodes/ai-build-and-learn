"""Shared Flyte config for the Illustrated Guide to AI Agents chapter projects.

The agents' brain is Qwen4-35B-A3B behind the vLLM app from ../qwen4/serve (an OpenAI-
compatible endpoint), so the agent tasks themselves are CPU-only and small: while vLLM is
up it holds ~100 GiB of the Spark's 119.7 GiB pool, which leaves ~12 GiB for every other
pod. Two chapters need the inside of a model, not just its text (ch2 logits/attention, ch9
image embeddings); they load small models on CPU in their own image.

DGX-Spark-pinned (arm64 + the devbox registry): drop PLATFORM/REGISTRY for a generic cluster.
"""

from __future__ import annotations

import os

import flyte

# Where this runs. "devbox" (default): the OSS Flyte devbox, project `agents`, brain =
# the qwen4-vllm app from ../qwen4/serve. "onebox": Union onebox (../union-onebox),
# project `bookclub` (the runs), brain = ../union-onebox/qwen4-brain, which lives in
# `flytesnacks` as shared infrastructure (same model, same pin as the devbox brain).
#   AGENTS_TARGET=onebox .venv/bin/flyte --config ~/.flyte/onebox/config.yaml run \
#       --project bookclub pipeline.py illustrated_agents_book
TARGET = os.environ.get("AGENTS_TARGET", "devbox")
if TARGET not in ("devbox", "onebox"):
    raise ValueError(f"AGENTS_TARGET must be devbox or onebox, not {TARGET!r}")
ONEBOX = TARGET == "onebox"

PLATFORM = ("linux/arm64",)
REGISTRY = None if ONEBOX else "localhost:30000"   # onebox builds remotely, own registry

# ── The brain ───────────────────────────────────────────────────────────────────
#
# Inside the cluster the vLLM app is a Knative service; from the host it is the devbox's
# app port. Point AGENT_BASE_URL / AGENT_MODEL at any other OpenAI-compatible server to
# swap the brain (set them when you `flyte run`; they are copied into every pod).
IN_POD = "KUBERNETES_SERVICE_HOST" in os.environ
if ONEBOX:
    # The onebox app's internal (in-pod) and public (host) addresses.
    _ONEBOX_APP = "qwen4-brain"
    # Pattern from the app pod's INTERNAL_APP_ENDPOINT_PATTERN: <project>-<domain>-<app>.
    _DEFAULT_URL = (f"http://flytesnacks-development-{_ONEBOX_APP}.onebox.svc.cluster.local/v1" if IN_POD
                    else f"http://{_ONEBOX_APP}.apps.127-0-0-1.nip.io:30080/v1")
else:
    _VLLM_APP = "qwen4-vllm-qwen4-development"
    _DEFAULT_URL = (f"http://{_VLLM_APP}.flyte.svc.cluster.local/v1" if IN_POD
                    else f"http://{_VLLM_APP}.localhost:30081/v1")
BASE_URL = os.environ.get("AGENT_BASE_URL") or _DEFAULT_URL
MODEL = os.environ.get("AGENT_MODEL", "qwen4-35b-a3b")

# ── Images ──────────────────────────────────────────────────────────────────────

# Exact pins: `>=` floors let the pod resolve newer libraries than the host venv, which
# quietly turns every host smoke test into a test of something else.
FLYTE_PINS = ("flyte==2.2.1", "connectrpc==0.10.*")  # 0.11 breaks flyte 2.2.1 runs
AGENT_PINS = (
    "openai==2.31.0",
    "httpx==0.28.1",
    "numpy==2.4.6",
    "matplotlib==3.11.2",
    "pillow==12.1.0",
    "pyarrow==22.0.0",
    "huggingface-hub==2.4.0",
    "mcp==1.26.0",
)

agent_image = (
    flyte.Image.from_debian_base(name="agents-book", registry=REGISTRY, platform=PLATFORM)
    .with_pip_packages(*FLYTE_PINS, *AGENT_PINS)
    .with_pip_packages("kubernetes==37.0.1")  # config.py builds the pod template in-pod too
)

# The small-model chapters: torch on CPU (the GPU belongs to vLLM). The plain-PyPI arm64
# torch wheel is the CUDA build; it runs on CPU when no GPU is requested.
torch_image = (
    flyte.Image.from_debian_base(name="agents-book-torch", registry=REGISTRY, platform=PLATFORM)
    .with_pip_packages(*FLYTE_PINS, *AGENT_PINS)
    .with_pip_packages("torch==2.14.1", "transformers==5.22.1", "tokenizers==0.23.3",
                       "safetensors==0.8.0", "scikit-image==0.26.0")
    .with_pip_packages("kubernetes==37.0.1")
)

# ── One shared Hugging Face cache ───────────────────────────────────────────────
#
# Small models and datasets (MATH-500 is already there) come from the devbox's shared
# cache instead of every pod's /tmp. The trap: k3s runs INSIDE the `flyte-devbox`
# container, so this hostPath resolves in that container, not on the host. Read-write,
# because huggingface_hub takes .lock files even when every file is present.
HF_MOUNT = "/mnt/hf"

try:
    from kubernetes.client import (
        V1Container,
        V1HostPathVolumeSource,
        V1PodSpec,
        V1Volume,
        V1VolumeMount,
    )

    hf_pod = flyte.PodTemplate(
        primary_container_name="primary",  # must be exactly "primary"
        pod_spec=V1PodSpec(
            containers=[V1Container(name="primary", volume_mounts=[
                V1VolumeMount(name="hf-cache", mount_path=HF_MOUNT)])],
            volumes=[V1Volume(name="hf-cache", host_path=V1HostPathVolumeSource(
                path="/hf-cache" if ONEBOX else "/var/lib/kubelet/hf-cache",
                type="DirectoryOrCreate"))],
        ),
    )
except ImportError:  # kubernetes missing from the host venv; the pods have it
    hf_pod = None

ENV_VARS = {
    # Pods import config.py too (Flyte builds child task specs in the parent pod), so
    # they must see the same target or children get the devbox hostPath and brain.
    "AGENTS_TARGET": TARGET,
    "HF_HUB_CACHE": f"{HF_MOUNT}/hub",
    "HF_DATASETS_CACHE": f"{HF_MOUNT}/datasets",
    "HF_HUB_ENABLE_HF_TRANSFER": "0",
    "HF_HUB_DOWNLOAD_TIMEOUT": "60",
    "MPLCONFIGDIR": "/tmp/mpl",
    "MPLBACKEND": "Agg",
    "TOKENIZERS_PARALLELISM": "false",
    # Pods see all 20 cores but get a few: size every thread pool to the quota, or each
    # one starts 20 threads and the pod spends its time throttled.
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    **{k: os.environ[k] for k in ("AGENT_BASE_URL", "AGENT_MODEL") if k in os.environ},
}

# ── Environments ────────────────────────────────────────────────────────────────

# Leaf work: one agent episode, one eval shard, one sub-agent. Small, so several fit next
# to vLLM at once.
worker_env = flyte.TaskEnvironment(
    name="agents-worker",
    image=agent_image,
    resources=flyte.Resources(cpu="1", memory="1Gi"),
    env_vars={**ENV_VARS, "OMP_NUM_THREADS": "1"},
    pod_template=hf_pod,
)

# Where model-written code runs (chapter 10): its own pod, never the agent's.
sandbox_env = flyte.TaskEnvironment(
    name="agents-sandbox",
    image=agent_image,
    resources=flyte.Resources(cpu="1", memory="1Gi"),
    env_vars={**ENV_VARS, "OMP_NUM_THREADS": "1"},
)

# CPU models for chapters 2 and 9.
torch_env = flyte.TaskEnvironment(
    name="agents-torch",
    image=torch_image,
    resources=flyte.Resources(cpu="6", memory="8Gi"),
    env_vars={**ENV_VARS, "OMP_NUM_THREADS": "6"},
    pod_template=hf_pod,
)

# A chapter: runs the agents (all HTTP to vLLM) and paints the report.
chapter_env = flyte.TaskEnvironment(
    name="agents-chapter",
    image=agent_image,
    resources=flyte.Resources(cpu="2", memory="2Gi"),
    env_vars={**ENV_VARS, "OMP_NUM_THREADS": "2"},
    pod_template=hf_pod,
    depends_on=[worker_env, sandbox_env],
)

# `illustrated_agents_book` only awaits chapters and stitches their reports: tiny on purpose, so it never
# starves the children it waits on.
orch_env = flyte.TaskEnvironment(
    name="agents-orch",
    image=agent_image,
    resources=flyte.Resources(cpu="1", memory="1Gi"),
    env_vars=ENV_VARS,
    depends_on=[chapter_env, torch_env],
)
