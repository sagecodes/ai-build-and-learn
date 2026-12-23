"""vLLM model-serving app for Gemma 4.

This defines the `vllm_app` AppEnvironment (importable by `chat_app.py`) and,
when run as `__main__`, prefetches the model from HF and deploys the server
to the Union onebox (GPU variant, see ../gpu). Copy of
topics/gemma4/gemma4-dgx-devbox/vllm_server.py, adapted for onebox:
the onebox image builder (no devbox registry), SDK pinned to the host's. The vLLM server speaks the OpenAI-compatible API on
port 8080; `/v1/chat/completions`, `/docs`, etc.

Deploy:
    python vllm_server.py
    # or, for the dense 31B variant:
    GEMMA_VARIANT=31b python vllm_server.py
    or:
    flyte serve vllm_server.py vllm_app
"""

from __future__ import annotations

from flyteplugins.vllm import VLLMAppEnvironment

import flyte
import flyte.app

from config import GPU_MEMORY_UTILIZATION, MODEL
from hf_cache import hf_cache_pod, hf_env_vars, hf_secret


# `from_base()` returns a frozen dataclass with platform=linux/amd64 and
# clone() doesn't expose a platform kwarg — bypass the freeze to set arm64.
# flyteplugins-vllm >= 2.10 needs vllm >= 0.26; the devbox's gemma4-cu130 image
# ships 0.19.1, so use a current release (Gemma 4 support is upstream).
_base = flyte.Image.from_base("vllm/vllm-openai:v0.35.0-aarch64")
object.__setattr__(_base, "platform", ("linux/arm64",))

image = (
    _base.clone(
        name="gemma4-vllm-image",
        extendable=True,
    )
    # Install into the base image's system Python (where vllm + torch already
    # live), not Flyte's /opt/venv — otherwise vllm-fserve can't import torch.
    .with_commands([
        "/usr/bin/python3 -m pip install --no-cache-dir flyte==2.17.2 flyteplugins-vllm==2.17.2 kubernetes"
    ])
)

# Loads straight from the shared HF cache (warm_cache.py fills it first);
# onebox's S3 can't hold >2 GiB objects, so no prefetch/RunOutput here.
vllm_app = VLLMAppEnvironment(
    name=MODEL.app_name,
    image=image,
    model_hf_path=MODEL.hf_repo,
    model_id=MODEL.model_id,
    resources=flyte.Resources(cpu="8", memory="64Gi", gpu=MODEL.gpu, disk="20Gi"),
    pod_template=hf_cache_pod,
    env_vars=hf_env_vars,
    secrets=[hf_secret],
    scaling=flyte.app.Scaling(
        replicas=(0, 1),
        scaledown_after=1800,   # cold starts are ~6 min, so amortize over a generous idle window
    ),
    # Union's console runs on the same port the devbox used; apps live at
    # http://<name>.apps.127-0-0-1.nip.io:30080
    requires_auth=False,
    extra_args=[
        "--max-model-len", str(MODEL.max_model_len),
        "--trust-remote-code",
        "--gpu-memory-utilization", GPU_MEMORY_UTILIZATION,
        # vLLM 0.35's flash-attn PTX is newer than the Spark's 580 driver can JIT
        # ("PTX compiled with an unsupported toolchain" at first prefill).
        "--attention-backend", "TRITON_ATTN",
    ],
)


if __name__ == "__main__":
    import pathlib

    flyte.init_from_config(root_dir=pathlib.Path(__file__).parent)
    print(f"Deploying vLLM server for {MODEL.model_id} (run warm_cache.py first)…")
    app = flyte.serve(vllm_app)
    print(f"vLLM app deployed: {app.url}")
    print(f"  OpenAI base URL: {app.url}/v1")
    print(f"  OpenAPI docs:    {app.url}/docs")
