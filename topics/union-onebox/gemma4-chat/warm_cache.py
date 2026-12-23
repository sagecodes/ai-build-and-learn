"""Download the model into the shared onebox HF cache, once.

Run this before deploying the vLLM app, so the app's cold start reads 52 GB
from local disk instead of downloading it inside Knative's startup deadline.

    uv run flyte --config ~/.flyte/onebox/config.yaml run warm_cache.py warm
"""

from __future__ import annotations

import flyte

from config import MODEL
from hf_cache import hf_cache_pod, hf_env_vars, hf_secret

env = flyte.TaskEnvironment(
    name="hf_warm_cache",
    image=flyte.Image.from_debian_base(platform=("linux/arm64",)).with_pip_packages(
        "flyte==2.17.2", "huggingface_hub>=0.34", "kubernetes"
    ),
    resources=flyte.Resources(cpu=4, memory="8Gi"),
    pod_template=hf_cache_pod,
    env_vars=hf_env_vars,
    secrets=[hf_secret],
)


@env.task
def warm(repo: str = MODEL.hf_repo) -> str:
    import os
    import time

    from huggingface_hub import snapshot_download

    t = time.time()
    path = snapshot_download(repo, token=os.environ.get("HF_TOKEN"), max_workers=8)
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)
    msg = f"{repo}: {size / 1e9:.1f} GB at {path} in {time.time() - t:.0f}s"
    print(msg, flush=True)
    return msg
