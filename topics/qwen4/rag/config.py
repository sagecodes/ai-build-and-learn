"""Shared Flyte config for the Qwen4 RAG demo.

Everything here is CPU-only: the model is the Qwen4 vLLM app from ../serve (or the one
the fine-tuning and RL demos redeploy with adapters; the base model keeps its name), and
retrieval is an ONNX embedder plus BM25 inside the task or app pod.

DGX-Spark-pinned (arm64 + the devbox registry): drop PLATFORM/REGISTRY for a generic cluster.
"""

from __future__ import annotations

import base64
import os
import pathlib

import flyte

# Imported only so `flyte run` ships them in the code bundle: the image recipe below
# reads their bytes, and a pod recomputes it.
import chat_server  # noqa: E402,F401
import retrieval  # noqa: E402,F401

PLATFORM = ("linux/arm64",)
REGISTRY = "localhost:30000"
PROJECT, DOMAIN = "qwen4", "development"

VLLM_APP = os.environ.get("QWEN4_VLLM_APP", "qwen4-vllm")
VLLM_URL = f"http://{VLLM_APP}-{PROJECT}-{DOMAIN}.flyte.svc.cluster.local"
MODEL = os.environ.get("QWEN4_MODEL", "qwen4-35b-a3b")
CHAT_APP = "qwen4-rag-chat"

FLYTE_PINS = ("flyte==2.2.1", "connectrpc==0.10.*")  # 0.11 breaks flyte 2.2.1 runs

_here = pathlib.Path(__file__).parent
# The chat server and the retrieval module are baked into the image (no code bundle), so
# deploy_chat can deploy the app from inside the pipeline. Embedded by content, not with
# with_source_file (whose hash includes the host path), so the tag computed in a pod
# matches the one built on the host.
_files = {name: base64.b64encode((_here / name).read_bytes()).decode()
          for name in ("retrieval.py", "chat_server.py")}

rag_image = (
    flyte.Image.from_debian_base(name="qwen4-rag", registry=REGISTRY, platform=PLATFORM)
    .with_pip_packages(
        *FLYTE_PINS,
        "fastembed==0.9.1",      # ONNX embeddings on CPU: no torch in the image
        "onnxruntime==1.32.0",
        "rank-bm25==0.2.2",
        "numpy==2.4.6",
        "openai==2.31.0",
        "gradio==5.42.0",        # gr.Chatbot(type="messages") is 5.x
    )
    .with_commands(
        ["mkdir -p /opt/rag"]
        + [f"echo {b64} | base64 -d > /opt/rag/{name}" for name, b64 in _files.items()]
        # Bake the embedder into the image: the chat app starts without a download.
        + ["cd /opt/rag && python -c 'import retrieval as r; from fastembed import TextEmbedding; "
           "TextEmbedding(r.EMBED_MODEL, cache_dir=r.EMBED_CACHE)'"]
    )
    .with_env_vars({"PYTHONPATH": "/opt/rag"})
)

# Four threads: pods get a 4-core quota but see every core, and ONNX/BLAS otherwise
# spawn one thread per visible core and thrash.
THREADS = {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}

rag_env = flyte.TaskEnvironment(
    name="qwen4-rag",
    image=rag_image,
    # Small on purpose: vLLM reserves 100 Gi of the node, and a run is two pods at once
    # (orchestrator + step). At 8 Gi each a run sat unschedulable for an hour (2026-12-08).
    # Embedding at batch 16 peaks at 0.9 GB (measured).
    resources=flyte.Resources(cpu="4", memory="3Gi"),
    env_vars=THREADS,
)
