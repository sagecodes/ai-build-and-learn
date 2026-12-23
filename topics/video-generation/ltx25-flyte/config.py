"""Flyte config for the LTX-2.5 demo.

LTX-2.5 (Lightricks, Aug 2026) is a 22B audio+video diffusion transformer with a
Gemma-4 text encoder. Three things are new versus the LTX-2.3 that the sibling
`videogen-flyte` demo ran, and this demo is built around them:

  1. a **duration head**: leave num_frames unset and the model picks the clip length
     from the prompt ("a door slams" is short, "a sunset over the bay" is long);
  2. a **dedicated prompt enhancer** (a small Gemma-4, opt-in);
  3. a new VAE trained at CRF 18 (was 33), so image conditioning is sharper.

── Storage is the design constraint, not the GPU ──────────────────────────────
The Spark's disk sits at ~82% used, and the kubelet evicts the WHOLE cluster
(control plane included) when free space drops under 15%. The full
`Lightricks/LTX-2.5-Diffusers` repo is 174GB. The old video demo's pattern
(fetch into a Flyte Dir) would cost that three times: the fetch pod's scratch disk,
the rustfs blob store, and the GPU pod's copy. Here:

  - Weights go ONCE into a hostPath cache inside the devbox, shared by every pod.
    They never touch rustfs (which also leaks heap on big transfers).
  - Only the files `LTX2Pipeline` actually loads are fetched. The repo ships the
    transformer twice (4- and 8-shard sets), a separate dev transformer, a LoRA,
    and a single-file copy of the connectors. Skipping those: ~174GB -> ~72GB.
  - download_weights checks node disk BEFORE it downloads and keeps checking while
    it does. If free space would cross the eviction line plus a margin, it stops.
"""

from __future__ import annotations

import os

import flyte
from kubernetes.client import (
    V1Container,
    V1HostPathVolumeSource,
    V1PodSpec,
    V1Volume,
    V1VolumeMount,
)

# Where this runs. "devbox" (default): the OSS Flyte devbox, plain pods, so every
# GPU task loads the model itself. "onebox": Union onebox (topics/union-onebox), where
# the GPU environment is a REUSABLE container: one warm process serves task after task,
# and ltx_core.get_pipeline keeps the 22B model loaded between them.
#   LTX_TARGET=onebox flyte --config ~/.flyte/onebox/config.yaml run commercial.py commercial
TARGET = os.environ.get("LTX_TARGET", "devbox")
if TARGET not in ("devbox", "onebox"):
    raise ValueError(f"LTX_TARGET must be devbox or onebox, not {TARGET!r}")
ONEBOX = TARGET == "onebox"

PLATFORM = ("linux/arm64",)
# onebox builds remotely and names its own registry.
REGISTRY = None if ONEBOX else "localhost:30000"
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"

REPO = "Lightricks/LTX-2.5-Diffusers"

# hostPath resolves INSIDE the k3s container. Devbox: /var/lib/kubelet there is a docker
# volume (survives `flyte stop`, NOT a `docker stop`, the container is --rm). Onebox:
# union-onebox/gpu/start-gpu.sh bind-mounts the host's ~/.cache/onebox-hf at /hf-cache,
# so the weights survive any recreate.
HF_CACHE_HOST = "/hf-cache" if ONEBOX else "/var/lib/kubelet/hf-cache"
HF_CACHE_MOUNT = "/mnt/hf"
# A plain local_dir, not the HF hub cache. huggingface_hub 2.x keeps blobs in a
# shared store, and loading by repo id lets diffusers decide to fetch "missing"
# components (the prompt enhancer, the dev transformer) on its own. Loading from a
# directory we filled means nothing downloads behind our back.
WEIGHTS_DIR = f"{HF_CACHE_MOUNT}/local/LTX-2.5-Diffusers"
# The same directory as seen from the host: `docker exec flyte-devbox ls <this>`.
WEIGHTS_HOST_DIR = f"{HF_CACHE_HOST}/local/LTX-2.5-Diffusers"

HF_SECRET = flyte.Secret(key="HF_TOKEN", as_env_var="HF_TOKEN")

# Exact pins. `>=` let earlier demos' pods drift from what was tested.
# diffusers 0.43 is the first with LTX-2.5 (duration head, Gemma-4 encoder);
# transformers 5.27 has Gemma4UnifiedForConditionalGeneration.
SPEC = (
    "diffusers==0.43.0",
    "transformers==5.27.1",
    "accelerate==1.16.0",
    "huggingface_hub==2.8.0",
    "hf-xet==1.8.2",   # Xet: chunked parallel downloads (replaces hf_transfer in hub 2.x)
    "safetensors==0.8.0",
    "sentencepiece",
    "protobuf",
    "pillow",
    "av",          # PyAV: diffusers' encode_video muxes LTX's audio with it
    "numpy",
)

image = (
    flyte.Image.from_debian_base(name="ltx25-image", registry=REGISTRY, platform=PLATFORM)
    .with_apt_packages("ffmpeg")
    .with_pip_packages("torch==2.14.0", "torchvision", index_url=TORCH_INDEX)
    .with_pip_packages(*SPEC)
    # config.py is imported in the pod too; own layer so it never busts the above.
    .with_pip_packages("kubernetes")
)
if ONEBOX:
    image = image.with_pip_packages("unionai-reuse")   # the reusable-container runtime

hf_cache_pod = flyte.PodTemplate(
    primary_container_name="primary",        # must be "primary"
    pod_spec=V1PodSpec(
        containers=[
            V1Container(
                name="primary",
                volume_mounts=[V1VolumeMount(name="hf-cache", mount_path=HF_CACHE_MOUNT)],
            )
        ],
        volumes=[
            V1Volume(
                name="hf-cache",
                host_path=V1HostPathVolumeSource(path=HF_CACHE_HOST, type="DirectoryOrCreate"),
            )
        ],
    ),
)

_BASE_ENV = {
    "LTX_TARGET": TARGET,   # the pod imports config.py too; keep it on the same target
    "HF_HOME": f"{HF_CACHE_MOUNT}",
    # Pods see 20 cores but get a 4-8 core quota; stop BLAS spawning 20 threads.
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}

_GPU_ENV = {
    **_BASE_ENV,
    # Video models JIT a lot of kernels; the default PTX cache evicts them per step.
    "CUDA_CACHE_MAXSIZE": "4294967296",
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    # Never let the GPU pod reach the hub; the weights are staged.
    "HF_HUB_OFFLINE": "1",
    # transformers 5.27 turns hub kernels ON by default when `kernels` is installed
    # (transformers pulls it in) and fetches kernels-community/activation at load.
    # Offline, that raises ValueError after the 24GB text encoder is already on the
    # GPU; in a reusable container every shot then retried and leaked it (hung the Spark).
    "USE_HUB_KERNELS": "NO",
}

# download_weights: CPU only, writes into the hostPath, so it needs almost no ephemeral disk.
download_env = flyte.TaskEnvironment(
    name="ltx25-download",
    image=image,
    resources=flyte.Resources(cpu="4", memory="8Gi", disk="10Gi"),
    secrets=[HF_SECRET],
    # HF_TOKEN (the project secret) is what lets the gated repo through, and it also
    # gets authenticated rate limits. Xet high-performance mode opens more parallel
    # range requests; the stall watchdog in ltx_core covers the lossy uplink.
    env_vars={**_BASE_ENV, "HF_HUB_DOWNLOAD_TIMEOUT": "60", "HF_XET_HIGH_PERFORMANCE": "1"},
    pod_template=hf_cache_pod,
)

# GPU: ~72GB of weights on the 119.7GiB unified pool. disk is small on purpose,
# because the only things written are a few-MB mp4s.
gpu_env = flyte.TaskEnvironment(
    name="ltx25-gpu",
    image=image,
    resources=flyte.Resources(cpu="8", memory="100Gi", gpu=1, disk="20Gi"),
    env_vars=_GPU_ENV,
    pod_template=hf_cache_pod,
    # Onebox: one warm replica (the box has one GPU). Shots queue to it and the model
    # stays loaded; after 10 idle minutes it shuts down and gives the GPU back. While
    # it is up it HOLDS the GPU, so another model's task waits until it idles out.
    reusable=flyte.ReusePolicy(replicas=1, idle_ttl=600, scaledown_ttl=600) if ONEBOX else None,
)

# Orchestrator: CPU only and tiny, or it would hold the box's one GPU while its
# GPU child waits forever for it.
orch_env = flyte.TaskEnvironment(
    name="ltx25-orch",
    image=image,
    resources=flyte.Resources(cpu="1", memory="2Gi", disk="2Gi"),
    # Required: Flyte builds each child task's spec INSIDE this pod by importing
    # config.py. Without LTX_TARGET here, the children would get the devbox hostPath
    # and no reuse policy (seen on onebox: PermissionError on /mnt/hf/local).
    env_vars={"LTX_TARGET": TARGET},
    depends_on=[download_env, gpu_env],
)
