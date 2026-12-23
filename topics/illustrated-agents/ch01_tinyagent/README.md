# Chapter 1: TinyAgent in a grid world

**Run:** `flyte run pipeline.py ch01_tinyagent`  ·  locally `python -m ch01_tinyagent.loop`

## The idea

The book's definition of an agent: anything that **perceives its environment through sensors and acts on it through actuators**, with an agent program choosing the action. This project makes each word a piece of code:

| book | here |
|---|---|
| environment | a grid world with walls, keys, locked doors and a goal ([`../worlds.py`](../worlds.py)) |
| sensors | `look()`, plus every tool result |
| actuators | `move(direction, steps)` |
| agent program | an LLM in a loop ([`../tinyagent.py`](../tinyagent.py)), or a random walker as the control |

TinyAgent is the whole loop in ~150 lines: `@tool` turns a typed, documented Python function into the JSON schema the model sees; `run()` sends the conversation, executes whatever tool calls come back, appends the results, and repeats until the model answers or the environment says it is done.

Four levels (an open room, a maze, one key and door, two keys whose order matters), three agent programs (random, reasoning off, reasoning low), several episodes each. **Every episode is its own Flyte action**, so each one can be opened on its own in the UI.

## What the report shows

- the exact tool schemas and system prompt the LLM receives: everything it ever knows about the world
- a turn-by-turn **replay** of the hardest level: the world after each turn next to what the agent thought and did
- success heatmap per level and agent, moves against the shortest route (found by breadth-first search), bumps, tokens

## Results

Qwen4-35B-A3B, 3 episodes per level and agent, 30-move budget (run `rnx9tqhz7gv4wqdp6cjh`):

| agent | open-room | maze | key-door | two-keys | moves / shortest | bumps | tokens out |
|---|---|---|---|---|---|---|---|
| random walker (control) | 67% | 0% | 0% | 0% | 2.88x | 18.2 | 0 |
| TinyAgent, reasoning off | 100% | 100% | 100% | 100% | 1.13x | 0.5 | 845 |
| TinyAgent, reasoning low | 100% | 100% | 100% | 100% | 1.04x | 0.1 | 861 |

- Same body, same budget: the brain is the whole difference (17% vs 100%).
- With reasoning on it made 1.9 tool calls per turn vs 1.0: it commits to a stretch of route, and 3 episodes planned the entire route in one turn and never looked again.
- Thinking was nearly free here (861 vs 845 tokens): the levels are small, so the payoff is fewer bumps, not more wins.
