"""Gradio chat UI: base Qwen4 and the GRPO adapter side by side, as a Flyte app.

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

import os

import flyte
import flyte.app

from config import ADAPTER_NAME, PLATFORM, REGISTRY, SAMPLING, SERVED_NAME, VLLM_URL

chat_image = (
    flyte.Image.from_debian_base(name="qwen4-chat", registry=REGISTRY, platform=PLATFORM)
    # gr.Chatbot(type="messages") is Gradio 5.x; 6.x changed the API.
    .with_pip_packages("gradio==5.42.0", "openai==2.31.0")
)


def make_chat_app(name: str, models: list[str], title: str, effort: str = "off") -> flyte.app.AppEnvironment:
    env = flyte.app.AppEnvironment(
        name=name,
        image=chat_image,
        resources=flyte.Resources(cpu="1", memory="2Gi"),
        port=7860,
        requires_auth=False,
        parameters=[
            flyte.app.Parameter(name="vllm_url", value=VLLM_URL, env_var="VLLM_URL"),
            flyte.app.Parameter(name="effort", value=effort),
            flyte.app.Parameter(name="models", value=",".join(models)),
            flyte.app.Parameter(name="title", value=title),
        ],
        scaling=flyte.app.Scaling(replicas=(0, 1), scaledown_after=3600),
    )
    env.server(chat_server)
    return env


def chat_server(vllm_url: str, models: str, title: str, effort: str):
    """Run the Gradio UI (blocking)."""
    import base64
    import mimetypes
    import time

    import gradio as gr
    from openai import OpenAI

    names = [m for m in models.split(",") if m]
    client = OpenAI(base_url=vllm_url.rstrip("/") + "/v1", api_key="none", timeout=3600)
    print(f"[chat] vLLM={vllm_url} models={names}", flush=True)

    def to_openai(history: list[dict], text: str, image: str | None) -> list[dict]:
        msgs = [{"role": m["role"], "content": m["content"]} for m in history
                if isinstance(m.get("content"), str) and not (m.get("metadata") or {}).get("title")]
        if image:
            mime = mimetypes.guess_type(image)[0] or "image/png"
            b64 = base64.b64encode(open(image, "rb").read()).decode()
            content = [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                       {"type": "text", "text": text}]
        else:
            content = text
        return msgs + [{"role": "user", "content": content}]

    def stream_one(model: str, messages: list[dict], effort: str):
        """Yield (thinking, answer, stats) as tokens arrive."""
        s = SAMPLING["instruct" if effort == "off" else "thinking"]
        t0, first, n = time.time(), None, 0
        thinking, answer = "", ""
        stream = client.chat.completions.create(
            model=model, messages=messages, stream=True, max_tokens=16384,
            temperature=s["temperature"], top_p=s["top_p"], presence_penalty=s["presence_penalty"],
            extra_body={"top_k": s["top_k"], "chat_template_kwargs": {"reasoning_effort": effort}},
        )
        for chunk in stream:
            if not chunk.choices:
                continue
            d = chunk.choices[0].delta
            r = getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
            if r or d.content:
                first = first or time.time()
                n += 1
            thinking += r or ""
            answer += d.content or ""
            dt = max(time.time() - (first or t0), 1e-6)
            yield thinking, answer, f"{model} · effort={effort} · {n / dt:.0f} chunks/s"

    def render(history, thinking, answer, stats):
        out = list(history)
        if thinking:
            out.append({"role": "assistant", "content": thinking,
                        "metadata": {"title": "🧠 Thinking", "status": "done" if answer else "pending"}})
        out.append({"role": "assistant", "content": answer or "…"})
        return out, stats

    def respond(text, image, effort, *histories):
        histories = [list(h) for h in histories]
        if not text:
            yield (*histories, *[""] * len(names), None, "")
            return
        user = {"role": "user", "content": text}
        base_msgs = [to_openai(h, text, image) for h in histories]
        histories = [h + [user] for h in histories]
        gens = [stream_one(m, msgs, effort) for m, msgs in zip(names, base_msgs)]
        state = [("", "", "")] * len(names)
        live = [True] * len(names)
        while any(live):  # round-robin the streams so the columns grow together
            for i, g in enumerate(gens):
                if not live[i]:
                    continue
                try:
                    state[i] = next(g)
                except StopIteration:
                    live[i] = False
            rendered = [render(h, *s) for h, s in zip(histories, state)]
            yield (*[r[0] for r in rendered], *[r[1] for r in rendered], None, "")

    with gr.Blocks(title=title) as demo:
        gr.Markdown(f"## {title}\nServed by vLLM on Flyte · `{vllm_url}`")
        with gr.Row():
            effort_radio = gr.Radio(["off", "low", "high", "xhigh"], value=effort, label="reasoning_effort")
        with gr.Row():
            bots, stats = [], []
            for m in names:
                with gr.Column():
                    bots.append(gr.Chatbot(type="messages", label=m, height=560))
                    stats.append(gr.Markdown())
        with gr.Row():
            image = gr.Image(type="filepath", label="image (optional)", height=120, scale=1)
            text = gr.Textbox(placeholder="Ask Qwen4…", scale=4, label="message")
        gr.Button("Clear").click(lambda: [[] for _ in names], outputs=bots)
        text.submit(respond, [text, image, effort_radio, *bots], [*bots, *stats, image, text])

    demo.queue().launch(server_name="0.0.0.0", server_port=7860)


chat_app = make_chat_app(
    "qwen4-grpo-chat", [SERVED_NAME, ADAPTER_NAME],
    "Qwen4 base vs GRPO-trained (Countdown puzzles, thinking off)")

if __name__ == "__main__":
    import pathlib

    flyte.init_from_config(root_dir=pathlib.Path(__file__).parent)
    app = flyte.serve(chat_app)
    print(f"Chat UI: {app.url}")
