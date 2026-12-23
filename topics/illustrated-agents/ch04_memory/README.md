# Chapter 4: memory, or what the agent forgets

**Run:** `flyte run pipeline.py ch04_memory`  ·  locally `python -m ch04_memory.memory`

## The idea

An LLM knows only what is in its context window, so a long conversation forces a design decision about what stays. A personal-assistant chat of 80 turns has 13 facts about the user planted at random turns (the dog's name, an allergy, a locker code; and a move from Lisbon to Porto that supersedes an earlier fact). Then four memory designs are quizzed on every fact:

| strategy | what the model sees when the question comes |
|---|---|
| full context | every turn so far |
| sliding window | the last 10 turns |
| running summary | a summary updated every 10 turns, plus the last 10 turns |
| long-term memory | facts extracted from every user message into a store, the 4 most relevant retrieved by BM25, plus the last 10 turns |

Three conversations, with the facts at different turns, so recall can be read against how long ago each fact was said.

## What the report shows

- the conversation as a strip of turns with the facts marked
- recall per strategy and a strategy-by-fact heatmap (hover for the actual answers)
- recall against "turns ago", context size over the conversation, and each strategy's upkeep cost
- context engineering made visible: the final summary and the memory store, with what was retrieved for one question

## Results

Qwen4-35B-A3B, 80 turns, 13 facts, 3 conversations (36 questions per strategy; run `rnx9tqhz7gv4wqdp6cjh`):

| strategy | recall | context tokens per question | upkeep tokens per conversation | stale city (Lisbon) |
|---|---|---|---|---|
| full context | 97% | 7,992 | 0 | 0/3 |
| sliding window | 3% | 1,071 | 0 | 0/3 |
| running summary | 97% | 1,366 | 9,735 | 0/3 |
| long-term memory | 83% | 1,132 | 7,803 | **3/3** |

- The sliding window forgets everything older than 10 turns, so it is the one real gap.
- The running summary matched full context at a sixth of the context, paid for with summarising calls.
- Long-term memory was the only design that got the update wrong, every time: the store keeps both "lives in Lisbon" and "moved to Porto", and retrieval does not know which is newer. A memory store needs a rule for conflicts, not just a search.
