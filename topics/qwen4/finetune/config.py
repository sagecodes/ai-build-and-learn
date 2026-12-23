"""Shared Flyte config for the Qwen4 fine-tuning demo.

Why the FP8 checkpoint is the training base: Qwen4-35B-A3B is ~56B parameters in total
(35B + a 20.5B n-gram embedding table). In BF16 that is 113.7 GB, which does not fit the
Spark's 119.7 GiB unified pool next to the OS, let alone with activations. bitsandbytes
4-bit doesn't rescue it either: the MoE experts are fused 3-D tensors that bnb skips.

Qwen's own FP8 release stores only the routed experts and the n-gram table in FP8 and
keeps everything else (attention, Gated DeltaNet, shared experts, routers) in BF16. So:

    frozen FP8 experts + n-gram table  (~57 GB)
  + LoRA on the BF16 projections        (trainable, ~100 MB)

transformers >= 5.26 ships backward passes through FP8 layers for exactly this.

DGX-Spark-pinned (GB10, arm64, CUDA 13): drop PLATFORM/REGISTRY for a generic cluster.
"""

from __future__ import annotations

import flyte

PLATFORM = ("linux/arm64",)
REGISTRY = "localhost:30000"

BASE_REPO = "Qwen/Qwen4-35B-A3B-FP8"
# Pinned commit. Qwen re-uploaded shards 31-33 (BF16 attention, DeltaNet, shared experts,
# lm_head) on 2026-12-07 as commit aeea6b31; an unpinned load silently trains a different
# model from the one vLLM serves and the baseline scored. Bump here, in ../serve/config.py
# and in the other demo folder together, then re-run fetch_weights + stage_weights.
BASE_REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
PROCESSOR_REPO = "huggingface/Qwen4-35B-A3B-processor"  # the model repo's tokenizer is remote code
SERVED_NAME = "qwen4-35b-a3b"        # base model name on the vLLM server
ADAPTER_NAME = "qwen4-35b-a3b-sft"   # the LoRA adapter, served next to the base
FFT_NAME = "qwen4-35b-a3b-fft"       # the fully fine-tuned checkpoint, served instead of the base
MODEL_NAMES = {"lora": ADAPTER_NAME, "fft": FFT_NAME}
DEFAULT_LR = {"lora": 1e-4, "fft": 1e-5}

# The vLLM app from ../serve. This demo redeploys it with the adapter attached; the base
# model keeps its name, so the chat UI and the agent keep working.
VLLM_APP = "qwen4-vllm"
PROJECT, DOMAIN = "qwen4", "development"
VLLM_URL = f"http://{VLLM_APP}-{PROJECT}-{DOMAIN}.flyte.svc.cluster.local"

# Model-card sampling per mode.
SAMPLING = {
    "thinking": dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0),
    "instruct": dict(temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5),
}

# BF16 projections only (the FP8 checkpoint keeps these in BF16; routed experts are FP8
# 3-D tensors, not modules, so the MLP names below only hit the shared expert).
LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",       # Qwen Sparse Attention
    "in_proj_qkv", "in_proj_z", "out_proj",       # Gated DeltaNet
    "gate_proj", "up_proj", "down_proj",          # shared expert
]

# Exact pins, matching the host venv where it matters: `>=` lets the pod drift.
TRAIN_SPEC = (
    "torch==2.14.1",
    "torchvision==0.29.1",
    "transformers==5.26.0",
    "peft==0.22.0",
    "trl==1.19.0",
    "accelerate==1.16.0",
    "datasets==5.2.0",
    "safetensors==0.8.0",
    "tokenizers==0.23.3",
    "huggingface-hub==2.4.0",
    # transformers fetches the FP8 matmul + causal-conv kernels from the Hub through it.
    "kernels==0.19.1",
    "flash-linear-attention==0.6.1",
    "numpy==2.4.6",
    "matplotlib==3.11.2",
    "flyte==2.2.1",
    "connectrpc==0.10.*",  # 0.11 breaks flyte 2.2.1 runs
)

train_image = (
    flyte.Image.from_debian_base(name="qwen4-train", registry=REGISTRY, platform=PLATFORM)
    .with_apt_packages("git", "build-essential")  # triton JIT needs a C compiler
    .with_pip_packages(*TRAIN_SPEC)
    .with_pip_packages("kubernetes==37.0.1")  # config.py builds the pod template in-pod too
    # the trainer's module (pipeline.py) imports the deploy steps, which import the vLLM plugin
    .with_pip_packages("flyteplugins-vllm==2.2.1")
)

# ── Shared model cache (see serve/config.py for the full story) ─────────────────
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

    hf_pod = flyte.PodTemplate(
        primary_container_name="primary",
        pod_spec=V1PodSpec(
            containers=[V1Container(
                name="primary",
                volume_mounts=[V1VolumeMount(name="hf-cache", mount_path=HF_MOUNT)],
            )],
            volumes=[V1Volume(
                name="hf-cache",
                host_path=V1HostPathVolumeSource(
                    path="/var/lib/kubelet/hf-cache", type="DirectoryOrCreate"),
            )],
        ),
    )
except ImportError:  # kubernetes missing from the host venv; the pods have it
    hf_pod = None

ENV = {
    "HF_HUB_CACHE": HF_HUB_CACHE,
    "HF_DATASETS_CACHE": f"{HF_MOUNT}/datasets",
    "HF_HUB_OFFLINE": "0",
    "TOKENIZERS_PARALLELISM": "false",
    "MPLCONFIGDIR": "/tmp/mpl",
    "TRITON_CACHE_DIR": f"{HF_MOUNT}/triton",  # compiled kernels survive pod restarts
    # One 119.7 GiB pool shared by GPU and OS: fragment less of it.
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    # The pod sees 20 cores but gets 8; size thread pools to the quota.
    "OMP_NUM_THREADS": "8",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}

# Light image for everything that only talks to the vLLM server over HTTP.
client_image = (
    flyte.Image.from_debian_base(name="qwen4-ft-client", registry=REGISTRY, platform=PLATFORM)
    .with_pip_packages(
        "flyte==2.2.1", "connectrpc==0.10.*",
        "openai==2.31.0", "httpx==0.28.1", "huggingface-hub==2.4.0",
        "pyarrow==26.0.1", "numpy==2.4.6", "matplotlib==3.11.2",
    )
    .with_pip_packages("kubernetes==37.0.1")
    # deploy_model / deploy_chat build the vLLM and chat app specs inside the pipeline
    .with_pip_packages("flyteplugins-vllm==2.2.1")
)

client_env = flyte.TaskEnvironment(
    name="qwen4-ft-client",
    image=client_image,
    resources=flyte.Resources(cpu="4", memory="8Gi", disk="10Gi"),
    env_vars={"HF_HUB_CACHE": HF_HUB_CACHE, "MPLCONFIGDIR": "/tmp/mpl"},
    pod_template=hf_pod,
)

gpu_env = flyte.TaskEnvironment(
    name="qwen4-train",
    image=train_image,
    # LoRA peaks at 59 GiB, fft ~85 (fp32 master weights + AdamW states for 1.8B params).
    # Node allocatable is 119.7 GiB and the cluster reserves ~11, so ~108 is the ceiling.
    resources=flyte.Resources(cpu="8", memory="100Gi", gpu=1, disk="50Gi"),
    env_vars=ENV,
    pod_template=hf_pod,
)
