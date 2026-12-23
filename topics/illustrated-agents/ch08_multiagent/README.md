# Chapter 8: a supervisor and its research workers

**Run:** `flyte run pipeline.py ch08_multiagent`  ·  locally `python -m ch08_multiagent.team`

## The idea

Eight comparison questions with checkable answers ("which of these three bridges has the longest main span?"), researched on Wikipedia through its open API (`wiki_search`, `wiki_read` with a `find` to jump to a passage). Two designs, same tools:

- **single agent**: one TinyAgent does all the research itself, one step after another
- **team**: a supervisor splits the question into one sub-question per thing being compared; each sub-question goes to a **worker agent running as its own Flyte action** (its own pod), all at once; the supervisor writes the answer from their reports

This is the chapter's orchestrator-workers pattern and a small deep-research agent at the same time.

## What the report shows

- tiles: right answers, wall clock, summed worker time and tokens for both designs
- a **timeline** of one question: the supervisor planning, the workers running side by side, the write-up, and the single agent's bar for comparison
- every worker's report and the supervisor's answer; a per-question table

## Results

Qwen4-35B-A3B on 8 Wikipedia comparison questions (run `rnx9tqhz7gv4wqdp6cjh`):

| design | right | seconds per question | tokens out per question |
|---|---|---|---|
| single agent | 8/8 | 90 | 488 |
| supervisor + parallel workers | 8/8 | 55 (wall clock), 89 summed over workers | 792 |

- The team was faster (0.60x the time) because each worker is its own pod researching in parallel; it cost 1.62x the tokens because every worker re-reads its own context and the supervisor reads every report.
- Accuracy did not change: these questions split cleanly into one lookup per item, which is the case a team is good at, and the single agent could do them too, just in sequence.
- An earlier run scored 7/8 for both; the miss was my answer key, which expected 6,961 m for Aconcagua where Wikipedia now says 6,967 m.
