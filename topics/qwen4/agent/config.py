"""Shared Flyte config for the Qwen4 agent demo.

The agent talks to the Qwen4 vLLM app from the serving demo (`../serve/vllm_server.py`),
so deploy that first. Everything here is CPU-only.

DGX-Spark-pinned (arm64 + the devbox registry): drop PLATFORM/REGISTRY for a generic cluster.
"""

from __future__ import annotations

import os

import flyte

PLATFORM = ("linux/arm64",)
REGISTRY = "localhost:30000"

# The vLLM app from ../serve (cluster-internal Knative DNS).
VLLM_APP = os.environ.get("QWEN4_VLLM_APP", "qwen4-vllm")
VLLM_URL = f"http://{VLLM_APP}-qwen4-development.flyte.svc.cluster.local"
MODEL = os.environ.get("QWEN4_MODEL", "qwen4-35b-a3b")

FLYTE_PINS = ("flyte==2.2.1", "connectrpc==0.10.*")  # 0.11 breaks flyte 2.2.1 runs

# The agent loop + web tools.
agent_image = (
    flyte.Image.from_debian_base(name="qwen4-agent", registry=REGISTRY, platform=PLATFORM)
    .with_pip_packages(
        *FLYTE_PINS,
        "openai==2.31.0",
        "httpx==0.28.1",
        "tavily-python==0.8.5",  # search API built for LLM agents (free tier: 1,000 credits/mo)
        "ddgs==9.16.1",          # open-source metasearch, no key: the fallback
        "trafilatura==2.4.0",    # article text out of arbitrary HTML
        "gradio==5.42.0",
    )
)

# Where model-written Python runs: its own image and pod, nothing else installed.
sandbox_image = (
    flyte.Image.from_debian_base(name="qwen4-sandbox", registry=REGISTRY, platform=PLATFORM)
    .with_pip_packages(
        *FLYTE_PINS,
        "numpy==2.4.6",
        "pandas==3.1.2",
        "matplotlib==3.11.2",
        "httpx==0.28.1",
    )
)

# Web search: Tavily when the project has a TAVILY_API_KEY secret, ddgs otherwise.
#   flyte create secret TAVILY_API_KEY --project qwen4 --domain development
# A task that requests a secret the project doesn't have fails to start, so ddgs-only mode
# is an explicit switch: QWEN4_SEARCH=ddgs flyte run agent.py research ...
SEARCH = os.environ.get("QWEN4_SEARCH", "tavily")
TAVILY_SECRET = flyte.Secret(key="TAVILY_API_KEY", as_env_var="TAVILY_API_KEY")

tools_env = flyte.TaskEnvironment(
    name="qwen4-agent-tools",
    image=agent_image,
    resources=flyte.Resources(cpu="1", memory="2Gi"),
    secrets=[TAVILY_SECRET] if SEARCH == "tavily" else [],
)

sandbox_env = flyte.TaskEnvironment(
    name="qwen4-sandbox",
    image=sandbox_image,
    resources=flyte.Resources(cpu="2", memory="4Gi"),
    env_vars={"MPLBACKEND": "Agg", "MPLCONFIGDIR": "/tmp/mpl"},
)

# The loop calls the tool tasks, so their environments deploy alongside it.
agent_env = flyte.TaskEnvironment(
    name="qwen4-agent",
    image=agent_image,
    resources=flyte.Resources(cpu="2", memory="4Gi"),
    depends_on=[tools_env, sandbox_env],
)
