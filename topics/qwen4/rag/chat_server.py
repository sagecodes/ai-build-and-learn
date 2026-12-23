"""The RAG chat UI process, run as the chat app's command (baked into the image).

Ask a question about the repo; the right-hand panel shows exactly which chunks were
retrieved and sent to Qwen4, so a wrong answer can be traced to retrieval or to the
model. Set the retriever to "off" to ask the same model with no sources at all.

A plain script, not a code bundle: settings arrive as environment variables set by
chat_app.py, and the index directory is downloaded by Flyte before this starts.
"""

import html
import os
import pathlib
import time


def main(vllm_url: str, model: str, index_dir: str, title: str) -> None:
    import gradio as gr
    from openai import OpenAI

    from retrieval import Index, closed_messages, rag_messages

    t0 = time.time()
    index = Index.load(pathlib.Path(index_dir))
    print(f"[rag] {len(index.chunks)} chunks loaded in {time.time() - t0:.1f}s; vLLM={vllm_url} model={model}",
          flush=True)
    client = OpenAI(base_url=vllm_url.rstrip("/") + "/v1", api_key="none", timeout=600)

    def sources_md(hits) -> str:
        if not hits:
            return "_Retrieval is off: the model answers from its own weights._"
        cards = []
        for n, h in enumerate(hits, 1):
            body = h.chunk["text"].split("\n\n", 1)[-1]
            snippet = html.escape(body[:600] + ("…" if len(body) > 600 else ""))
            cards.append(f"**[{n}]** `{h.chunk['crumb']}`  \n<sub>score {h.score:.3f}</sub>\n\n"
                         f"<div style='font-size:12px;opacity:.8;white-space:pre-wrap'>{snippet}</div>")
        return "\n\n---\n\n".join(cards)

    def respond(question, history, method, k, effort):
        history = list(history or [])
        if not question:
            yield history, "", ""
            return
        hits = [] if method == "off" else index.search(question, int(k), method)
        prior = [{"role": m["role"], "content": m["content"]} for m in history if isinstance(m.get("content"), str)]
        msgs = closed_messages(question) if method == "off" else rag_messages(question, hits)
        msgs = msgs[:1] + prior + msgs[1:]
        history = history + [{"role": "user", "content": question}]
        answer, t, n = "", time.time(), 0
        stream = client.chat.completions.create(
            model=model, messages=msgs, stream=True, max_tokens=4096, temperature=0.3,
            extra_body={"chat_template_kwargs": {"reasoning_effort": effort}})
        src = sources_md(hits)
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                answer += chunk.choices[0].delta.content
                n += 1
                yield history + [{"role": "assistant", "content": answer}], src, ""
        stats = f"{model} · retriever={method} · k={k} · effort={effort} · {n / max(time.time() - t, 1e-6):.0f} chunks/s"
        yield history + [{"role": "assistant", "content": answer}], src, stats

    with gr.Blocks(title=title) as demo:
        gr.Markdown(f"## {title}\n{len(index.chunks)} chunks from the repo's topic READMEs, "
                    "searched on every question. Sources used are on the right.")
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(type="messages", height=560)
                box = gr.Textbox(placeholder="e.g. What gpu-memory-utilization should vLLM use on the Spark?",
                                 show_label=False)
                stats = gr.Markdown()
                with gr.Row():
                    method = gr.Dropdown(["hybrid", "dense", "bm25", "off"], value="hybrid", label="retriever")
                    k = gr.Slider(1, 10, value=5, step=1, label="chunks (k)")
                    effort = gr.Dropdown(["off", "low", "high"], value="off", label="thinking")
                gr.ClearButton([chat, box])
            with gr.Column(scale=2):
                gr.Markdown("### Retrieved sources")
                src = gr.Markdown()
        box.submit(respond, [box, chat, method, k, effort], [chat, src, stats]).then(lambda: "", None, box)

    demo.queue().launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main(os.environ["VLLM_URL"], os.environ.get("MODEL", "qwen4-35b-a3b"), os.environ["INDEX_DIR"],
         os.environ.get("TITLE", "Ask the repo (Qwen4 + RAG)"))
