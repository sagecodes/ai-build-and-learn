"""Flyte config for the commercial generator: LTX-2.5 shots + ACE-Step music + Qwen3-TTS voiceover.

Three models, two images, no new big downloads:

  video   LTX-2.5 (22B)          ltx25 image   weights ALREADY staged by ltx25-flyte's
                                               download_weights (hostPath, 70GB)
  music   ACE-Step 1.5 XL sft    ltx25 image   diffusers 0.43 ships AceStepPipeline, so
                                               the video image runs it too (11.5GB)
  voice   Qwen3-TTS 1.7B         tts-qwen      qwen-tts pins its own transformers, so it
          CustomVoice                          needs the TTS demo's image (4.5GB)

Both image definitions are copied VERBATIM from their home demos
(topics/video-generation/ltx25-flyte, topics/text-to-speech/tts-flyte). Same name and
layers means the same tag in the devbox registry, so nothing rebuilds.

Every weight lives in the devbox hostPath cache (`/mnt/hf` in pods), never in rustfs:
`stage_models` pulls the two audio models into the HF hub cache there once, with the
same disk guard the LTX download uses (the kubelet evicts the whole cluster under 15%
free disk).

Runs land in the `video-generation` project, next to the LTX demo: it has the HF_TOKEN
secret and the LTX weights are already there.
"""

from __future__ import annotations

import os

import flyte
import flyte.app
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

PROJECT = os.environ.get("FLYTE_PROJECT", "video-generation")
DOMAIN = os.environ.get("FLYTE_DOMAIN", "development")

# ── Weights ──────────────────────────────────────────────────────────────────────
HF_CACHE_HOST = "/var/lib/kubelet/hf-cache"     # inside the flyte-devbox container
HF_CACHE_MOUNT = "/mnt/hf"
LTX_DIR = f"{HF_CACHE_MOUNT}/local/LTX-2.5-Diffusers"   # staged by ltx25-flyte

MUSIC_REPO = "ACE-Step/acestep-v15-xl-sft-diffusers"     # ungated, ~11.5GB
VOICE_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"      # ungated, ~4.5GB
VOICE_TOKENIZER_REPO = "Qwen/Qwen3-TTS-Tokenizer-12Hz"
AUDIO_REPOS = (MUSIC_REPO, VOICE_REPO, VOICE_TOKENIZER_REPO)
AUDIO_MODELS_GB = 17.0                                    # what the disk preflight asks for

# Qwen3-TTS CustomVoice's built-in speakers (the 1.7B also takes a style instruction).
VOICES = ("Ryan", "Aiden", "Eric", "Dylan", "Uncle_Fu", "Vivian", "Serena", "Ono_Anna", "Sohee")

HF_SECRET = flyte.Secret(key="HF_TOKEN", as_env_var="HF_TOKEN")

# ── Images (verbatim copies; see the module docstring) ───────────────────────────
LTX_SPEC = (
    "diffusers==0.43.0",
    "transformers==5.27.1",
    "accelerate==1.16.0",
    "huggingface_hub==2.8.0",
    "hf-xet==1.8.2",
    "safetensors==0.8.0",
    "sentencepiece",
    "protobuf",
    "pillow",
    "av",
    "numpy",
)

ltx_image = (
    flyte.Image.from_debian_base(name="ltx25-image", registry=REGISTRY, platform=PLATFORM)
    .with_apt_packages("ffmpeg")
    .with_pip_packages("torch==2.14.0", "torchvision", index_url=TORCH_INDEX)
    .with_pip_packages(*LTX_SPEC)
    .with_pip_packages("kubernetes")
)

_TTS_COMMON = ("soundfile", "numpy", "matplotlib", "huggingface_hub", "hf_transfer", "kubernetes")

voice_image = (
    flyte.Image.from_debian_base(name="tts-qwen", registry=REGISTRY, platform=PLATFORM)
    .with_apt_packages("git", "ffmpeg", "espeak-ng")
    .with_pip_packages("torch", "torchaudio", index_url=TORCH_INDEX)
    .with_pip_packages(*_TTS_COMMON)
    .with_pip_packages("qwen-tts")
)

# The studio: a launcher, no torch. Gradio pinned like the other studios.
app_image = (
    flyte.Image.from_debian_base(name="cgen-studio", registry=REGISTRY, platform=PLATFORM)
    .with_pip_packages("flyte==2.2.1", "connectrpc==0.10.*", "gradio==5.42.0", "kubernetes")
)

# ── Pods ─────────────────────────────────────────────────────────────────────────
hf_cache_pod = flyte.PodTemplate(
    primary_container_name="primary",
    pod_spec=V1PodSpec(
        containers=[V1Container(
            name="primary",
            volume_mounts=[V1VolumeMount(name="hf-cache", mount_path=HF_CACHE_MOUNT)])],
        volumes=[V1Volume(
            name="hf-cache",
            host_path=V1HostPathVolumeSource(path=HF_CACHE_HOST, type="DirectoryOrCreate"))],
    ),
)

_BASE_ENV = {
    "HF_HOME": HF_CACHE_MOUNT,         # hub cache at /mnt/hf/hub, shared by every pod
    "OMP_NUM_THREADS": "1",            # pods see 20 cores, get a 4-8 core quota
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
_GPU_ENV = {
    **_BASE_ENV,
    "CUDA_CACHE_MAXSIZE": "4294967296",
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HUB_OFFLINE": "1",             # GPU pods never reach the hub; stage_models did
}

# Pulls the two audio models into the hostPath hub cache. CPU only.
stage_env = flyte.TaskEnvironment(
    name="cgen-stage",
    image=ltx_image,
    resources=flyte.Resources(cpu="4", memory="8Gi", disk="10Gi"),
    secrets=[HF_SECRET],
    env_vars={**_BASE_ENV, "HF_HUB_DOWNLOAD_TIMEOUT": "60", "HF_XET_HIGH_PERFORMANCE": "1"},
    pod_template=hf_cache_pod,
)

# One LTX shot: 70GB of weights on the 119.7GiB unified pool.
video_env = flyte.TaskEnvironment(
    name="cgen-video",
    image=ltx_image,
    resources=flyte.Resources(cpu="8", memory="100Gi", gpu=1, disk="20Gi"),
    env_vars=_GPU_ENV,
    pod_template=hf_cache_pod,
)

# The music bed: an 11.5GB pipeline, short render.
music_env = flyte.TaskEnvironment(
    name="cgen-music",
    image=ltx_image,
    resources=flyte.Resources(cpu="4", memory="40Gi", gpu=1, disk="10Gi"),
    env_vars=_GPU_ENV,
    pod_template=hf_cache_pod,
)

# The voiceover: a 1.7B TTS model.
voice_env = flyte.TaskEnvironment(
    name="cgen-voice",
    image=voice_image,
    resources=flyte.Resources(cpu="4", memory="24Gi", gpu=1, disk="10Gi"),
    env_vars=_GPU_ENV,
    pod_template=hf_cache_pod,
)

# The writer: LTX's own text encoder IS a full Gemma-4 (48 layers, tied LM head, chat
# template in tokenizer/), so drafting a storyboard needs no extra download.
writer_env = flyte.TaskEnvironment(
    name="cgen-writer",
    image=ltx_image,
    resources=flyte.Resources(cpu="4", memory="48Gi", gpu=1, disk="10Gi"),
    env_vars=_GPU_ENV,
    pod_template=hf_cache_pod,
)

# The mix: ffmpeg only.
mix_env = flyte.TaskEnvironment(
    name="cgen-mix",
    image=ltx_image,
    resources=flyte.Resources(cpu="4", memory="8Gi", disk="10Gi"),
    env_vars=_BASE_ENV,
)

# Orchestrator: CPU only and tiny, or it would hold the GPU its children wait for.
orch_env = flyte.TaskEnvironment(
    name="cgen-orch",
    image=ltx_image,
    resources=flyte.Resources(cpu="1", memory="2Gi", disk="4Gi"),
    depends_on=[stage_env, writer_env, video_env, music_env, voice_env, mix_env],
)

APP_NAME = "cgen-studio"
APP_PORT = 7866          # 7862 imagegen, 7863 videogen, 7864 tts, 7865 acestep
