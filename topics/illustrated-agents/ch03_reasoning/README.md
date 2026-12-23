# Chapter 3: buying accuracy with test-time compute

**Run:** `flyte run pipeline.py ch03_reasoning`  ·  locally `python -m ch03_reasoning.test_time`

## The idea

The paradigm shift the chapter describes: spend compute when answering, not only when training. Its two families, measured on the same problems:

- **search against a verifier**: sample N answers with reasoning off, then pick one: **majority vote** (self-consistency), **best-of-N** scored by a verifier (the model grading each candidate's correctness, 0-100), or **weighted vote**. **Pass@N** (any of the N right) is the ceiling a perfect verifier would reach.
- **modifying the proposal distribution**: a model trained to reason first; Qwen4's `reasoning_effort` (off, low, high) changes how long it thinks before answering.

The problems are **AIME 2024 + 2025** (60 competition problems with integer answers, so grading is exact). MATH-500 level 5 was the first choice, but Qwen4 solved every sampled problem with reasoning off, which leaves nothing to buy (`--set math500` still runs it).

## What the report shows

- one chart: accuracy against completion tokens per problem (log scale) for every method
- how long it thinks on each problem, right vs wrong
- one problem's whole candidate pool as chips: each sample's answer, the verifier's confidence, the votes

## Results

Qwen4-35B-A3B on 60 AIME problems (2024 + 2025), 8 samples for the search methods (run `rjpn8hx8pln4nq26m6j7`):

| method | accuracy | tokens per problem |
|---|---|---|
| one answer, reasoning off | 57% | 2,324 |
| one answer, reasoning low | 85% | 4,986 |
| one answer, reasoning high | **90%** | 6,902 |
| majority vote, N = 8 (reasoning off) | 72% | 18,936 |
| best-of-8 with the model as verifier | 60% | 26,239 |
| verifier-weighted vote, N = 8 | 68% | 26,239 |
| pass@8 (oracle ceiling) | 82% | 18,936 |

- **Moving the proposal distribution beat searching over it.** One high-effort answer scored 90% on 6,902 tokens; the best search over eight quick answers scored 72% on almost three times the tokens, and even a perfect picker would top out at 82%.
- **A search is only as good as its picker.** Best-of-N with the model grading its own answers went down (63% to 60%) as N grew: its confidence does not track correctness. Plain majority vote, which needs no verifier, did best.
- **Long traces mean stuck, not careful.** At high effort, right answers used a median 2,764 tokens and wrong ones 16,591; 3 of 60 hit the 32,000-token limit without answering.
- With 60 problems a rate wobbles by about 6 points (1 standard error), so only gaps over about 13 points are real. Off vs high (+33) clears that easily.
