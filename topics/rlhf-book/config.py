"""Shared Flyte config for the RLHF book chapter projects.

Every chapter post-trains a small language model (Qwen2.5 0.5B) on the one GPU, so one
image and one GPU environment serve them all. The pipeline imports every chapter at the
top (so `flyte run` bundles them), so every chapter's imports must exist in this image.

DGX-Spark-pinned (GB10, arm64, CUDA 13): the plain-PyPI torch wheel for linux/arm64 is
already the cu130 build (checked: torch.cuda.is_available() on the host venv). Drop the
platform and registry pins for a generic Flyte 2 cluster.
"""

from __future__ import annotations

import flyte

PLATFORM = ("linux/arm64",)
REGISTRY = "localhost:30000"

# Exact pins, matching the host venv: `>=` floors let the pod resolve newer libraries
# than the host, which quietly turns every host smoke test into a test of something else.
SPEC = (
    "torch==2.14.1",
    "transformers==5.22.1",
    "tokenizers==0.23.3",
    "datasets==5.1.0",
    "accelerate==1.15.0",
    "safetensors==0.8.0",
    "huggingface-hub==2.4.0",
    "numpy==2.4.6",
    "matplotlib==3.11.2",
    "flyte==2.2.1",
    # 0.11 breaks flyte 2.2.1 runs ('Headers' not callable).
    "connectrpc==0.10.*",
)

image = (
    flyte.Image.from_debian_base(name="rlhf-book", registry=REGISTRY, platform=PLATFORM)
    .with_pip_packages(*SPEC)
    # Not a flyte dependency, but config.py builds a pod template with it inside the pod
    # too. Its own layer, so adding it never invalidates the big torch layer above.
    .with_pip_packages("kubernetes==37.0.1")
)

HF_SECRET = flyte.Secret(key="HF_TOKEN", as_env_var="HF_TOKEN")

# ── One shared model cache ──────────────────────────────────────────────────────
#
# Every chapter loads the same few checkpoints (the 0.5B policy, a reward model or two),
# and every pod would download them again into its own /tmp. Instead the Hugging Face
# cache lives in the devbox and is mounted into each pod: the first pod downloads, the
# rest reuse it.
#
# The trap: k3s runs INSIDE the `flyte-devbox` container, so a hostPath resolves against
# that container's filesystem, not the real host. /var/lib/kubelet is a docker volume
# there, so the cache also survives `flyte stop devbox`. Mounted read-write because
# huggingface_hub takes .lock files inside the cache even when every file is present.
HF_MOUNT = "/mnt/hf"

try:
    from kubernetes.client import (
        V1Container,
        V1HostPathVolumeSource,
        V1PodSpec,
        V1Volume,
        V1VolumeMount,
    )

    # No resources here: the SDK merges the TaskEnvironment's Resources into the
    # template's primary container, so gpu=1 still applies.
    _hf_pod = flyte.PodTemplate(
        primary_container_name="primary",  # must be exactly "primary"
        pod_spec=V1PodSpec(
            containers=[
                V1Container(
                    name="primary",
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
except ImportError:  # kubernetes missing from the host venv; the pods have it
    _hf_pod = None

_ENV_VARS = {
    "HF_HUB_CACHE": f"{HF_MOUNT}/hub",
    "HF_DATASETS_CACHE": f"{HF_MOUNT}/datasets",
    # hf_transfer ignores socket timeouts, so a stalled CDN route hangs forever. The plain
    # downloader with a read timeout fails fast and resumes.
    "HF_HUB_ENABLE_HF_TRANSFER": "0",
    "HF_HUB_DOWNLOAD_TIMEOUT": "60",
    "MPLCONFIGDIR": "/tmp/mpl",
    "TOKENIZERS_PARALLELISM": "false",
    # GB10 shares one 119.7 GiB pool between the GPU and the OS: fragment less of it.
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    # The pod sees all 20 host cores but gets 8: one thread per BLAS pool, or every pool
    # spawns 20 threads and the pod spends its time throttled.
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}

# One chapter on the GPU. The box has exactly one GPU, so chapters run one at a time.
gpu_env = flyte.TaskEnvironment(
    name="rlhf-chapter",
    image=image,
    resources=flyte.Resources(cpu="8", memory="48Gi", gpu=1, disk="40Gi"),
    secrets=[HF_SECRET],
    env_vars=_ENV_VARS,
    pod_template=_hf_pod,
)

# The `book` orchestrator only awaits its children and stitches their reports together.
# CPU-only on purpose: an orchestrator holding the GPU would deadlock its own children.
orch_env = flyte.TaskEnvironment(
    name="rlhf-orch",
    image=image,
    resources=flyte.Resources(cpu="1", memory="2Gi"),
    env_vars=_ENV_VARS,
    depends_on=[gpu_env],
)
