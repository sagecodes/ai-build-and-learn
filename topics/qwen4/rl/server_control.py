"""Start and stop the vLLM app from inside a task.

The Spark has one GPU and one 119.7 GiB memory pool: vLLM holds ~75% of it while up, and
LoRA training on the FP8 base peaks at 59 GiB. They can't overlap, so the pipeline removes
the server before training, and serve_adapter.py redeploys it with the new adapter.

Delete, not deactivate: on this devbox `App.deactivate()` made Knative bring the revision
straight back up with a fresh pod, which kept the GPU and left the trainer Pending.
"""

from __future__ import annotations

import logging

import flyte

from config import DOMAIN, PROJECT, VLLM_APP

log = logging.getLogger(__name__)


async def _app():
    from flyte.remote import App

    try:
        await flyte.init_in_cluster.aio(project=PROJECT, domain=DOMAIN)
    except Exception as e:  # already initialized, or running on the host
        log.info(f"init_in_cluster skipped: {e!r}")
    return await App.get.aio(VLLM_APP, project=PROJECT, domain=DOMAIN)


async def stop_server() -> None:
    from flyte.remote import App

    try:
        await _app()  # also initializes the client
    except Exception as e:  # already gone (e.g. a rerun after the server was removed)
        log.info(f"{VLLM_APP} not deployed, nothing to stop: {e!r}")
        return
    log.info(f"deleting {VLLM_APP} to free the GPU (serve_adapter.py brings it back)")
    await App.delete.aio(VLLM_APP, project=PROJECT, domain=DOMAIN)


async def start_server() -> None:
    try:
        app = await _app()
    except Exception as e:
        raise RuntimeError(
            f"The {VLLM_APP} app isn't deployed. Deploy it first: "
            f"`python ../serve/vllm_server.py` (base) or `python serve_adapter.py <run>`.") from e
    if not app.is_active():
        log.info(f"starting {VLLM_APP}")
        await app.activate.aio(wait=False)
