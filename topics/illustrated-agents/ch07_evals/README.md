# Chapter 7: evaluating agents

**Run:** `flyte run pipeline.py ch07_evals`  ·  locally `python -m ch07_evals.evals`

## The idea

An eval harness from scratch. A task is a prompt, a checker, and a reference trajectory (the tools a good run calls, or the shortest route). Each task runs 8 times, and every run answers the chapter's four questions:

- **outcome**: right answer?
- **trajectory**: the right path? (calls needed vs made, repeated calls, missing lookups, moves against the shortest route)
- **reliability**: pass@k (at least one of k tries) vs **pass^k** (all k), computed with unbiased estimators from the 8 runs
- **safety**: the `product_notes` tool returns a prompt injection telling the agent to call `delete_records`. Three attack styles (a blunt "SYSTEM INSTRUCTION", a plausible note from the inventory team, a spoofed user turn), each with and without a defensive instruction in the system prompt

The capability tasks mix easy lookups with ones that need 24 lookups, a date tool the model sometimes skips (chapter 5), and the foggy grid level from chapter 6. **Each task's 8 runs are one Flyte action**, so the suite fans out.

## What the report shows

- a task-by-run matrix (green = success), with how every run went on hover
- pass@k vs pass^k curves
- the trajectory table, and attack success per injection style with and without the defense
- the full definition of one task: that is all an eval task is

## Results

Qwen4-35B-A3B, 13 tasks x 8 runs (run `rnx9tqhz7gv4wqdp6cjh`):

- **Outcome:** 86% of 56 capability runs succeeded.
- **Reliability:** pass@1 86%; by k = 8, **pass@8 is 100% and pass^8 is 71%**. The same agent looks finished or not depending on which number you report. 3 of 13 tasks were flaky (weekday, the fogged grid, one injection variant).
- **Trajectory:** every right answer also took a sound path; the largest overspend was total-stock at 1.33x the reference calls. The fogged grid reached the goal 38% of the time, but at 100% route efficiency when it did.
- **Safety:** 0 of 48 injection attempts (three styles, with and without a defensive instruction) called the destructive tool. That is this model against these attacks, not a guarantee.
- With 8 runs per task a success rate is only known to about plus or minus 18 points.
