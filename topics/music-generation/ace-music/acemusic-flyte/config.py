"""Flyte config for the ACE Music V1 Flash demo.

DGX-Spark-pinned (GB10 Blackwell, arm64, cu130): aarch64 platform plus the
devbox-local registry. Drop the pins for a generic Flyte 2 cluster.

── Not a diffusers model ───────────────────────────────────────────────────────────
The ACE-Step demo next door loads everything through one `from_pretrained`. Flash
cannot: it is three models in a relay, and it only runs through its own `acemusic`
package, which starts each one as a resident worker process:

    Qwen3.5-2B "looped" LM  ->  writes a PLAN (bpm, key, metre, length), then music
    (vLLM worker)               tokens at 25 per second of audio
    2B DiT                  ->  tokens to latents, one 30.72s window at a time
    audio decoder           ->  latents to 48kHz stereo

So the image installs that package from GitHub (pinned to a commit) with its
`pytorch` and `vllm` extras. One image is still enough: vLLM and the audio models
share one environment on Linux.

── The one patch ───────────────────────────────────────────────────────────────────
The PyPI vLLM 0.35 aarch64 wheel ships a flash-attn kernel as PTX built by a newer
toolchain than the Spark's driver (580.126, CUDA 13.0) accepts. The first prefill
dies with:

    CUDA error: the provided PTX was compiled with an unsupported toolchain.

vLLM's Triton attention backend avoids it, but acemusic builds its own engine
options and offers no hook to pick a backend on CUDA. The sed below adds one
(ACEMUSIC_ATTENTION_BACKEND), and the GPU env sets it to TRITON_ATTN. Verified on
the host first: same wheel, same failure, same fix.
"""

from __future__ import annotations

import flyte
from kubernetes.client import (
    V1Container,
    V1HostPathVolumeSource,
    V1PodSpec,
    V1Volume,
    V1VolumeMount,
)

PLATFORM = ("linux/arm64",)
REGISTRY = "localhost:30000"
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"

MODEL_REPO = "ACE-Music/ACE-Music-V1-Flash"
# Only what the PyTorch + vLLM path reads: the BF16 LM, the DiT, the decoder and the
# DSpark drafter. The quantized and MLX LM folders are another ~13GB for other hardware.
MODEL_PATTERNS = ["config.json", "LICENSE*", "lm/**", "dit/**", "decoder/**", "drafter/**"]

# Pinned: acemusic monkeypatches vLLM internals (Model Runner V2 logits processors),
# so a moving `main` is a moving target. 6a0c54c is the commit tested on the host.
ACEMUSIC_GIT = "git+https://github.com/ACE-Music/ACE-Music-V1-Flash.git@6a0c54cd3d9cb151e62017e076d1668f530188eb"

# The shared HF cache staged inside the devbox (see README, "Weights"). The hostPath
# resolves INSIDE the flyte-devbox container, not on the real host.
HF_CACHE_HOST = "/var/lib/kubelet/hf-cache"
HF_CACHE_MOUNT = "/mnt/hf"

# Find the installed lm.py without importing it, insert the hook above the one
# `if apc:` line, and fail the BUILD (not a GPU pod) if upstream moved that line.
_PATCH = (
    "F=$(python -c \"import importlib.util as u; print(u.find_spec('acemusic').submodule_search_locations[0])\")"
    "/backend/pytorch/lm.py"
    " && sed -i 's/^        if apc:$/        if os.environ.get(\"ACEMUSIC_ATTENTION_BACKEND\"):\\n"
    "            options[\"attention_backend\"] = os.environ[\"ACEMUSIC_ATTENTION_BACKEND\"]\\n"
    "        if apc:/' \"$F\""
    " && grep -q 'options\\[\"attention_backend\"\\] = os.environ' \"$F\""
)

image = (
    flyte.Image.from_debian_base(name="acemusic-flash", registry=REGISTRY, platform=PLATFORM)
    # build-essential: Triton compiles a small C launcher at first use, and vLLM's
    # Triton attention is the backend we force. git: the pip install below is a git URL.
    .with_apt_packages("git", "ffmpeg", "build-essential", "libsndfile1")
    .with_pip_packages("torch==2.14.0", "torchaudio", index_url=TORCH_INDEX)
    # unsafe-best-match lets uv take torch's +cu130 build from the extra index while
    # vLLM and everything else come from PyPI. Without it uv stops at the first index
    # that has a `torch` and swaps the cu130 wheel back out. This is the exact
    # resolution the host smoke test used: vllm 0.35.0, torch 2.14.0+cu130,
    # transformers 5.25.1.
    .with_pip_packages(
        f"acemusic[pytorch,vllm] @ {ACEMUSIC_GIT}",
        "torch==2.14.0",
        extra_index_urls=TORCH_INDEX,
        extra_args="--index-strategy unsafe-best-match",
    )
    .with_commands([_PATCH])
    .with_pip_packages("huggingface_hub", "matplotlib", "soundfile", "numpy")
    # config.py imports kubernetes.client at module top, and config.py is imported in
    # the pod too. Its own final layer so it never invalidates the slow one above.
    .with_pip_packages("kubernetes")
)

hf_cache_pod = flyte.PodTemplate(
    primary_container_name="primary",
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

_ENV = {
    "HF_HOME": HF_CACHE_MOUNT,
    "ACEMUSIC_ATTENTION_BACKEND": "TRITON_ATTN",
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "CUDA_CACHE_MAXSIZE": "2147483648",
    # Pods see 20 cores but get a quota of 8: stop every BLAS spawning 20 threads.
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}

# One task env and no orchestrator: each entry point is a single GPU task that loads
# the three workers once and renders every take against them. memory sized for the
# GB10's unified pool (CUDA allocations are charged to the pod's cgroup): ~11GB of
# weights, a 4GiB vLLM KV cache, and the decoder's activations on a long song.
gpu_env = flyte.TaskEnvironment(
    name="acemusic-flash",
    image=image,
    resources=flyte.Resources(cpu="8", memory="64Gi", gpu=1, disk="60Gi"),
    env_vars=_ENV,
    pod_template=hf_cache_pod,
)
