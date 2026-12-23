"""The RAG chat UI as a Flyte app: Gradio + retrieval in one small CPU pod.

The pipeline's index (a flyte.io.Dir) is a parameter: Flyte downloads it into the pod
before the server starts and hands over its local path in INDEX_DIR.

    python chat_app.py <index-dir-uri>     # or let pipeline.py deploy it
"""

from __future__ import annotations

import flyte
import flyte.app
import flyte.io

from config import CHAT_APP, DOMAIN, MODEL, PROJECT, THREADS, VLLM_URL, rag_env, rag_image

TITLE = "Ask the repo: Qwen4 + retrieval over the build-learn READMEs"


def make_chat_app(index: flyte.io.Dir, image=rag_image) -> flyte.app.AppEnvironment:
    return flyte.app.AppEnvironment(
        name=CHAT_APP,
        image=image,
        args=["python", "/opt/rag/chat_server.py"],
        resources=flyte.Resources(cpu="2", memory="2Gi"),
        env_vars=THREADS,
        port=7860,
        requires_auth=False,
        parameters=[
            flyte.app.Parameter(name="vllm_url", value=VLLM_URL, env_var="VLLM_URL"),
            flyte.app.Parameter(name="model", value=MODEL, env_var="MODEL"),
            flyte.app.Parameter(name="title", value=TITLE, env_var="TITLE"),
            flyte.app.Parameter(name="index", value=index, download=True, mount="/opt/index",
                                env_var="INDEX_DIR"),
        ],
        scaling=flyte.app.Scaling(replicas=(0, 1), scaledown_after=3600),
    )


@rag_env.task
async def deploy_chat(index: flyte.io.Dir) -> str:
    """Pipeline step: (re)deploy the chat app on this index."""
    await flyte.init_in_cluster.aio(project=PROJECT, domain=DOMAIN)
    # This task runs in rag_image, so it exists; pass its URI so nothing is built here.
    app = make_chat_app(index, image=rag_image.uri)
    try:
        handle = await flyte.with_servecontext(copy_style="none").serve.aio(app)
        return str(getattr(handle, "url", "") or app.name)
    except RuntimeError as e:
        # flyte.serve gives up on the first failed condition, and a readiness probe that
        # times out while Gradio boots is one. Knative keeps going: trust the endpoint.
        print(f"flyte.serve reported {e!r}; waiting on the app itself", flush=True)
    import asyncio

    import httpx

    url = f"http://{CHAT_APP}-{PROJECT}-{DOMAIN}.flyte.svc.cluster.local"
    async with httpx.AsyncClient(timeout=10) as c:
        for _ in range(60):
            try:
                if (await c.get(url)).status_code == 200:
                    return url
            except httpx.HTTPError:
                pass
            await asyncio.sleep(10)
    raise TimeoutError(f"{CHAT_APP} never answered at {url}")


if __name__ == "__main__":
    import pathlib
    import sys

    flyte.init_from_config(root_dir=pathlib.Path(__file__).parent)
    app = flyte.with_servecontext(copy_style="none").serve(make_chat_app(flyte.io.Dir(path=sys.argv[1])))
    print(f"Chat UI: {app.url}")
