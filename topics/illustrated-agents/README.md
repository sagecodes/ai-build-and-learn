# An Illustrated Guide to AI Agents: one learning project per chapter

These are my own learning projects, inspired by the concepts in each chapter of *An Illustrated Guide to AI Agents* by Maarten Grootendorst and Jay Alammar (O'Reilly). Building something I can run, watch and poke at is how I make an idea stick, so each chapter's core idea gets turned into a small project here.

**This is not a replacement for the book, not even close.** The book is where the real explanations live, and the illustrations are the whole point. These projects only make sense next to it:

👉 **[An Illustrated Guide to AI Agents on O'Reilly](https://www.oreilly.com/library/view/an-illustrated-guide/9798341662681/)**

An agent is an LLM in a loop: it perceives (reads its context), decides (writes text, often a tool call), and acts (the tool runs), then perceives the result and goes again. The book builds that loop up piece by piece: the LLM itself, reasoning, memory, tools, planning, evaluation, then multi-agent, multi-modal and code agents.

Each chapter gets a folder with a small project, run as a **Flyte workflow** on the devbox. That fits agents unusually well: an agent run is a trajectory of steps, and Flyte turns the pieces of it (an episode, an eval task, a sub-agent, a code sandbox) into actions you can see, retry and fan out. Every chapter ships a **visual Flyte report** that shows the mechanism, not just a score: the agent's trajectory replayed step by step (what it saw, what it thought, which tool it called, what came back), token-level views where the LLM itself is the subject, and charts that repaint live while the run goes. Every "what to notice" sentence is generated from the run's own numbers.

## Chapter map

| Ch | Book chapter | Project | Flyte shape |
|---|---|---|---|
| 1 | Introduction | [ch01_tinyagent](ch01_tinyagent): **TinyAgent** drives a robot through grid levels (keys, locked doors); a random walker with the same body is the control; turn-by-turn replays | one action per episode |
| 2 | Large language models | [ch02_llm](ch02_llm): a 0.6B open model taken apart on CPU: tokenization costs, the next-token distribution at every step, temperature and top-p, attention in all 28 layers, the logit lens, the KV cache timed | one CPU task |
| 3 | Reasoning LLMs | [ch03_reasoning](ch03_reasoning): AIME 2024 + 2025 under every test-time-compute strategy: the reasoning-effort dial, majority vote, best-of-N with a verifier, weighted vote, pass@N; accuracy against tokens spent | one task, ~1,000 LLM calls |
| 4 | Memory | [ch04_memory](ch04_memory): an 80-turn chat with 13 planted facts (one updated); full context vs sliding window vs running summary vs extracted long-term memory with retrieval | one task |
| 5 | Tool usage, learning, and protocols | [ch05_tools](ch05_tools): with vs without tools on four kinds of question; a cryptic vs documented tool; the same tools served over **MCP** from a subprocess, drawn as a sequence diagram | one task + an MCP server |
| 6 | Planning and reflection | [ch06_planning](ch06_planning): the robot in the fog (5x5 view): ReAct vs plan-then-execute vs plan + replan vs **Reflexion** (lessons written after each failure) | one task |
| 7 | Evaluating agents | [ch07_evals](ch07_evals): an eval harness from scratch: outcome, trajectory, pass@k vs pass^k, and three prompt-injection attacks with and without a defense | one action per eval task |
| 8 | Multi-agent systems | [ch08_multiagent](ch08_multiagent): a supervisor splits Wikipedia research questions across worker agents running in parallel pods; vs one agent doing it all; a timeline of who ran when | one action per worker |
| 9 | Multi-modal understanding | [ch09_multimodal](ch09_multimodal): what an image costs in tokens (measured on Qwen4), CLIP's shared image-text space, and **TinyAgent with eyes**: the grid robot navigating from pictures only | one CPU task |
| 10 | Code agents and code LLMs | [ch10_code](ch10_code): HumanEval in one shot vs as a code agent that runs, reads errors and fixes; model-written code only ever runs in sandbox pods | one sandbox action per shard |

## What came out

All on Qwen4-35B-A3B served from the Spark; each chapter README has the full table and the run id.

| Ch | Headline |
|---|---|
| 1 | Same robot, same tools: a random walker reaches the goal 17% of the time, TinyAgent 100%, at 1.04x to 1.13x the shortest route |
| 2 | The right answer first leads at layer 26 of 28; the KV cache makes late tokens 3.4x cheaper (386 vs 1,318 ms on CPU) |
| 3 | AIME: one high-effort answer 90% on 6.9k tokens beats majority vote over 8 quick answers (72% on 18.9k); best-of-N with a self-verifier got *worse* with N |
| 4 | Sliding window recalls 3%, running summary 97% at a sixth of the context; long-term memory is the only design that answered with the city the user moved away from (3/3) |
| 5 | Tools take date questions from 0% to 62%, not 100%: the model sometimes skips the clock and states a date from its weights. A cryptic tool works first try 0% of the time vs 100% documented |
| 6 | In the fog, plan-then-execute and plan + replan reach the goal 0% of the time, ReAct 58%, Reflexion 92% |
| 7 | pass@8 100% vs pass^8 71% for the same agent; 0 of 48 prompt injections worked |
| 8 | Supervisor + parallel workers: same accuracy (8/8), 0.60x the time, 1.62x the tokens |
| 9 | not yet run: needs the vision-enabled vLLM deploy |
| 10 | HumanEval 94% one shot vs 98% as a code agent; the loop fixed 9 and broke 2 |

## The brain

Every agent talks to an **OpenAI-compatible endpoint** through [`brain.py`](brain.py), so the brain is swappable:

- **Default: Qwen4-35B-A3B** (open weights, FP8) served by vLLM from [`../qwen4/serve`](../qwen4/serve): tool calling, images, and a reasoning-effort dial. It is already in the devbox's model cache.
- Chapters 2 and 9 also load small open models in the task (Qwen3-0.6B-Base, CLIP ViT-B/32) on CPU, because they need the inside of a model, not just its text.
- Any other OpenAI-compatible server works: set `AGENT_BASE_URL` / `AGENT_MODEL` when you `flyte run` (they are copied into every pod).

Requests are streamed. The vLLM app sits behind Knative, which drops a request that has not started replying within about five minutes, and a long reasoning answer (chapter 3) takes longer than that.

**Chapter 9 needs the vision-enabled server.** `../qwen4/serve/vllm_server.py` serves images; the adapter deployments in `../qwen4/rl` and `../qwen4/finetune` pass `--language-model-only` and do not. Chapter 9 stops with a clear message if the server is text-only.

## The shared pieces

| file | what it is |
|---|---|
| [`tinyagent.py`](tinyagent.py) | the agent loop (~150 lines): `@tool` turns a typed, documented function into a schema; `TinyAgent.run` loops perceive, decide, act; every beat is recorded as a `Step` for the replays |
| [`brain.py`](brain.py) | one streamed chat call, with token and timing bookkeeping |
| [`worlds.py`](worlds.py) | the grid world (chapters 1, 6, 7, 9): levels, sensors, actuators, fog, a BFS solver for the shortest route, SVG and PNG rendering |
| [`report.py`](report.py) | report building blocks: trajectory replays, token shading, line charts, heatmaps, timelines, sliders |
| [`pipeline.py`](pipeline.py) | one Flyte task per chapter, plus `illustrated_agents_book` (all of them) |
| [`config.py`](config.py) | images, task environments, the shared Hugging Face cache mount |

## Setup

```bash
cd topics/illustrated-agents
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt

flyte create project --id agents --name agents     # once
flyte create config --endpoint dns:///localhost:30080 --insecure --builder local \
    -p agents -d development -o .flyte/config.yaml

# the brain (see ../qwen4/README.md); it scales to zero when idle, and the first request wakes it
cd ../qwen4/serve && python vllm_server.py
```

```bash
flyte run pipeline.py ch01_tinyagent                          # one chapter: the run is named after it
flyte run pipeline.py ch06_planning --args "--repeats 8"      # with script flags
flyte run pipeline.py illustrated_agents_book                 # every chapter, one after another, a tab each
flyte run pipeline.py illustrated_agents_book --chapters '[1,4,5]'
python -m ch04_memory.memory --turns 40 --seeds 1             # locally, against the devbox's vLLM
```

Devbox setup, ports, and how to see reports from a laptop or phone: [`../dgx-spark-flyte`](../dgx-spark-flyte).
