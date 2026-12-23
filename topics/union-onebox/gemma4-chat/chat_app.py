"""Gradio chat UI for Gemma 4, fronting the vLLM server.

Deploy (after `python vllm_server.py` has finished):
    python chat_app.py
    GRADIO_SHARE=1 python chat_app.py   # public HTTPS tunnel, for remote browsers
"""

from __future__ import annotations

import os

import flyte
import flyte.app

from config import CHAT_APP_NAME, MODEL


_propagated_envs = {k: os.environ[k] for k in ("GRADIO_SHARE",) if k in os.environ}


chat_image = (
    flyte.Image.from_debian_base(
        name="gemma4-chat-image",
        platform=("linux/arm64",),
    )
    # gr.Chatbot(type="messages") needs Gradio 5.x — 6.x dropped the kwarg, 4.x has no messages format.
    .with_pip_packages("flyte==2.17.2", "gradio==5.42.0", "openai>=1.50.0")
)

env = flyte.app.AppEnvironment(
    name=CHAT_APP_NAME,
    image=chat_image,
    resources=flyte.Resources(cpu="1", memory="2Gi"),
    port=7860,
    requires_auth=False,
    env_vars=_propagated_envs,
    parameters=[
        flyte.app.Parameter(
            name="vllm_url",
            # Resolved at serve time to the vLLM app's in-cluster URL (onebox
            # names services differently from the devbox).
            value=flyte.app.AppEndpoint(app_name=MODEL.app_name),
            env_var="VLLM_URL",
        ),
        flyte.app.Parameter(name="model_id", value=MODEL.model_id),
    ],
    scaling=flyte.app.Scaling(
        replicas=(0, 1),
        scaledown_after=1800,   # match vLLM so the UI doesn't outlive the model
    ),
)


def _split_thinking(text: str) -> tuple[str, str]:
    """Split a Gemma-4 chat response into (thinking, answer).

    Gemma 4 IT wraps its chain-of-thought in `<|channel>thought\\n...<channel|>`
    special tokens (kept visible via `skip_special_tokens=False`). Robust to
    partial markers so it works on an incrementally-growing streaming buffer.
    """
    OPEN, OPEN_TAIL = "<|channel>", "thought\n"
    CLOSE = "<channel|>"
    j = text.find(OPEN)
    if j == -1:
        return "", text.strip()
    pre = text[:j]
    rest = text[j + len(OPEN):]
    if rest.startswith(OPEN_TAIL):
        rest = rest[len(OPEN_TAIL):]
    k = rest.find(CLOSE)
    if k == -1:
        thinking, answer = rest, pre
    else:
        thinking = rest[:k]
        answer = (pre + rest[k + len(CLOSE):])
    return thinking.strip(), answer.strip()


@env.server
def chat_server(vllm_url: str, model_id: str):
    """Run the Gradio chat UI. Blocking."""
    import sys
    import traceback
    try:
        _run(vllm_url, model_id)
    except BaseException as e:
        print(f"!!! chat_server crashed: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        raise


def _run(vllm_url: str, model_id: str):
    import threading
    import time
    import urllib.request

    import gradio as gr
    from openai import OpenAI

    print("[chat_server] gradio version:", gr.__version__, flush=True)
    base_url = vllm_url.rstrip("/") + "/v1"
    print(f"[chat_server] Connecting to vLLM at {base_url} (model={model_id})", flush=True)
    client = OpenAI(base_url=base_url, api_key="not-used")

    # Knative keep-alive: traffic via the gradio.live tunnel bypasses the
    # queue-proxy sidecar on :8012, so Knative sees zero ingress and scales
    # the pod (and the tunnel) down. Poke :8012 from inside the pod whenever
    # there's recent chat activity, so legitimate use resets the idle timer.
    last_activity_ts = [0.0]
    KEEPALIVE_PERIOD_S = 60
    ACTIVITY_WINDOW_S = 300

    def _keepalive_loop():
        while True:
            time.sleep(KEEPALIVE_PERIOD_S)
            if time.time() - last_activity_ts[0] > ACTIVITY_WINDOW_S:
                continue
            try:
                urllib.request.urlopen("http://localhost:8012/", timeout=3)
            except Exception:
                pass

    threading.Thread(target=_keepalive_loop, daemon=True).start()

    DEFAULT_SYSTEM = "You are a helpful assistant."

    CHARS_PER_TOKEN = 3.5   # heuristic for converting the thinking-budget slider to a char cap
    MAX_TOTAL_TOKENS = 4096

    def chat(message, history, system_prompt, enable_thinking, think_budget,
             temperature, top_p):
        if not message or not message.strip():
            yield "", history
            return

        last_activity_ts[0] = time.time()

        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": "", "metadata": {"title": "🧠 Thinking"}},
            {"role": "assistant", "content": ""},
        ]
        yield "", history

        sys_text = system_prompt.strip() or "You are a helpful assistant."
        msgs = [{"role": "system", "content": sys_text}]
        for t in history[:-2]:
            if "metadata" in t:
                continue   # skip the prior thinking-panel placeholders
            msgs.append({"role": t["role"], "content": t["content"]})

        budget_chars = int(think_budget * CHARS_PER_TOKEN) if think_budget else 0

        stream = client.chat.completions.create(
            model=model_id,
            messages=msgs,
            stream=True,
            temperature=float(temperature),
            top_p=float(top_p),
            max_tokens=MAX_TOTAL_TOKENS,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
                # Keep <|channel>/<channel|> visible so _split_thinking can find the boundary.
                "skip_special_tokens": False,
            },
        )

        buf = ""
        capped = False
        try:
            for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                if not delta:
                    continue
                buf += delta
                thinking, answer = _split_thinking(buf)
                history[-2]["content"] = thinking
                history[-1]["content"] = answer
                yield "", history

                # Cap thinking only if we're still in the thought block (answer empty).
                if (budget_chars and not answer and len(thinking) >= budget_chars):
                    capped = True
                    break
        finally:
            stream.close()

        if capped:
            history[-2]["content"] += f"\n\n_[capped at ~{think_budget} tokens]_"
            yield "", history

            # Second pass: thinking off, force a direct answer using the truncated thought as priming.
            followup = msgs + [
                {"role": "assistant", "content": history[-2]["content"]},
                {"role": "user", "content": "Stop thinking. Give your final answer now, concisely."},
            ]
            answer_stream = client.chat.completions.create(
                model=model_id,
                messages=followup,
                stream=True,
                temperature=float(temperature),
                top_p=float(top_p),
                max_tokens=MAX_TOTAL_TOKENS,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False},
                    "skip_special_tokens": False,
                },
            )
            buf2 = ""
            try:
                for chunk in answer_stream:
                    delta = chunk.choices[0].delta.content or ""
                    if not delta:
                        continue
                    buf2 += delta
                    _, ans = _split_thinking(buf2)
                    history[-1]["content"] = ans
                    yield "", history
            finally:
                answer_stream.close()

        if not history[-2]["content"]:
            history.pop(-2)
            yield "", history

    with gr.Blocks(title=f"Gemma 4 Chat ({model_id})") as demo:
        gr.Markdown(
            f"# Gemma 4 Chat\n"
            f"Served by vLLM on Flyte. Model: `{model_id}` · Endpoint: `{base_url}`"
        )
        with gr.Row():
            temperature = gr.Slider(0.0, 1.5, value=1.0, step=0.05, label="Temperature")
            top_p = gr.Slider(0.1, 1.0, value=0.95, step=0.05, label="Top-p")
            think_budget = gr.Slider(
                0, 4000, value=0, step=100,
                label="Thinking budget (tokens, 0 = unlimited)",
                info="Caps the chain-of-thought. When hit, we stop reasoning and re-prompt for a direct answer.",
            )
        with gr.Row():
            system_prompt = gr.Textbox(
                value=DEFAULT_SYSTEM, label="System prompt", lines=2, scale=4,
            )
            enable_thinking = gr.Checkbox(
                value=True, label="Enable thinking",
                info="Adds <|think|> to the system prompt — model reasons step-by-step before answering.",
                scale=1,
            )
        chatbot = gr.Chatbot(type="messages", label="Conversation", height=500)
        msg = gr.Textbox(label="Your message", placeholder="Type and press Enter")
        with gr.Row():
            send = gr.Button("Send", variant="primary")
            clear = gr.Button("Clear")

        inputs = [msg, chatbot, system_prompt, enable_thinking, think_budget, temperature, top_p]
        outputs = [msg, chatbot]
        msg.submit(chat, inputs=inputs, outputs=outputs)
        send.click(chat, inputs=inputs, outputs=outputs)
        clear.click(lambda: [], outputs=chatbot)

    share = os.environ.get("GRADIO_SHARE", "0") == "1"
    # Capture launch()'s URLs and flush ourselves — Gradio's own print gets buffered inside the pod.
    _, local_url, share_url = demo.launch(
        server_name="0.0.0.0", server_port=7860, share=share, prevent_thread_lock=True,
    )
    print(f"[chat_server] local URL: {local_url}", flush=True)
    if share_url:
        print(f"[chat_server] PUBLIC HTTPS URL: {share_url}", flush=True)
    else:
        print("[chat_server] no share URL (set GRADIO_SHARE=1 on deploy)", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    import pathlib

    flyte.init_from_config(root_dir=pathlib.Path(__file__).parent)
    app = flyte.with_servecontext(interactive_mode=True).serve(env)
    print(f"Chat UI deployed: {app.url}")
