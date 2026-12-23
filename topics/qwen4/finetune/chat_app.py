"""Gradio chat UI: base Qwen4 and the fine-tuned adapter side by side, as a Flyte app.

(A copy of ../serve/chat_app.py so this demo stands alone.)

- the `reasoning_effort` dial (off / low / high / xhigh) per message
- Qwen4's thinking streamed into its own collapsible panel (vLLM's qwen4 reasoning
  parser returns it separately from the answer)
- image input: Qwen4 is natively multimodal
- with two or more model names, every message goes to all of them side by side. The
  fine-tuning and RL demos use this to show the base model next to their LoRA adapter,
  both served by one vLLM process.

    python chat_app.py      # deploy after serve_adapter.py
"""

from __future__ import annotations

import base64
import json
import pathlib

import flyte
import flyte.app

from config import (ADAPTER_NAME, DOMAIN, PLATFORM, PROJECT, REGISTRY, SAMPLING, SERVED_NAME,
                    VLLM_URL, )

import chat_server  # noqa: E402,F401  (ships chat_server.py in the code bundle)

_SERVER_B64 = base64.b64encode(
    (pathlib.Path(__file__).parent / "chat_server.py").read_bytes()).decode()

chat_image = (
    flyte.Image.from_debian_base(name="qwen4-chat", registry=REGISTRY, platform=PLATFORM)
    # gr.Chatbot(type="messages") is Gradio 5.x; 6.x changed the API.
    .with_pip_packages("gradio==5.42.0", "openai==2.31.0", "connectrpc==0.10.*")
    # The server is baked into the image and run as a plain command: no code bundle, so
    # deploy_chat can deploy it from inside the pipeline. Embedded by content (not
    # with_source_file, whose hash includes the host path) so the image tag computed inside
    # a pod matches the one built on the host.
    .with_commands([f"mkdir -p /opt/chat && echo {_SERVER_B64} | base64 -d > /opt/chat/chat_server.py"])
)
SERVER_CMD = ["python", "/opt/chat/chat_server.py"]

# deploy_chat runs in the chat image, so `flyte run pipeline.py finetune` builds it.
chat_env = flyte.TaskEnvironment(
    name="qwen4-ft-chat",
    image=chat_image,
    resources=flyte.Resources(cpu="1", memory="1Gi"),
)


def make_chat_app(name: str, models: list[str], title: str, effort: str = "off",
                  template: str = "{text}") -> flyte.app.AppEnvironment:
    return flyte.app.AppEnvironment(
        name=name,
        image=chat_image,
        args=SERVER_CMD,
        resources=flyte.Resources(cpu="1", memory="2Gi"),
        port=7860,
        requires_auth=False,
        parameters=[
            flyte.app.Parameter(name="vllm_url", value=VLLM_URL, env_var="VLLM_URL"),
            flyte.app.Parameter(name="effort", value=effort, env_var="EFFORT"),
            flyte.app.Parameter(name="models", value=",".join(models), env_var="MODELS"),
            flyte.app.Parameter(name="title", value=title, env_var="TITLE"),
            flyte.app.Parameter(name="sampling", value=json.dumps(SAMPLING), env_var="SAMPLING"),
            # wraps each message, e.g. in the instruction a classifier adapter was trained on
            flyte.app.Parameter(name="template", value=template, env_var="TEMPLATE"),
        ],
        scaling=flyte.app.Scaling(replicas=(0, 1), scaledown_after=3600),
    )


chat_app = make_chat_app(
    "qwen4-sft-chat", [SERVED_NAME, ADAPTER_NAME],
    "Qwen4 base vs fine-tuned (thinking off: the fine-tune's home turf)")

@chat_env.task
async def deploy_chat(model: str = ADAPTER_NAME, method: str = "lora", app_name: str = "qwen4-sft-chat",
                      title: str = "Qwen4 base vs fine-tuned (thinking off: the fine-tune's home turf)",
                      template: str = "{text}") -> str:
    """Pipeline step: the chat UI. LoRA: base and adapter side by side; fft: the tuned model."""
    await flyte.init_in_cluster.aio(project=PROJECT, domain=DOMAIN)
    if method == "lora":
        app = make_chat_app(app_name, [SERVED_NAME, model], title, template=template)
    else:
        app = make_chat_app("qwen4-sft-chat", [model],
                            "Qwen4, fully fine-tuned (thinking off: the fine-tune's home turf)")
    # This task runs in chat_image, so it exists; pass its URI so nothing is built here.
    app = app.clone_with(name=app.name, image=chat_image.uri)
    handle = await flyte.with_servecontext(copy_style="none").serve.aio(app)
    return str(getattr(handle, "url", "") or app.name)


if __name__ == "__main__":
    import pathlib

    flyte.init_from_config(root_dir=pathlib.Path(__file__).parent)
    app = flyte.with_servecontext(copy_style="none").serve(chat_app)
    print(f"Chat UI: {app.url}")
