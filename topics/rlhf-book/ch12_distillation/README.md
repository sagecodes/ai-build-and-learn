# Chapter 12: Synthetic data and distillation

**Book chapter:** *Synthetic Data & Distillation*
**Run:** `flyte run pipeline.py ch12_distillation`  ·  locally `python -m ch12_distillation.distill`

## The core idea

A bigger model (the **teacher**) is better at something than a small one (the **student**). Two ways to pass that on:

- **Off-policy:** the teacher writes solutions, a checker keeps the correct ones, and the student is fine-tuned on them. This is how most synthetic-data pipelines work.
- **On-policy:** the *student* writes the solutions and the teacher grades every token: at each position, how far is the student's next-token distribution from the teacher's (reverse KL)? Dense feedback, on exactly the mistakes the student makes.

## How the code does it

[`distill.py`](distill.py): teacher Qwen2.5-1.5B-Instruct, student Qwen2.5-0.5B-Instruct, GSM8K graded by chapter 7's checker. Both share a tokenizer, so the per-token comparison is exact. Off-policy: the teacher solves 2,000 problems and the student is fine-tuned on the 1,084 it got right. On-policy: 60 steps of reverse-KL distillation, 32 problems each, on the student's own samples. The KL is computed only at completion positions, so the full-vocabulary softmax fits in memory.

## What it shows

```
  300 test problems (±2.6 points of noise)
  student, before                     29.0%
  off-policy (SFT on 1,084 solutions)  29.3%
  on-policy, step 15                  38.7%
  on-policy, step 60                  30.7%
  teacher (1.5B)                      51.7%
```

- **Off-policy SFT did nothing measurable.** One reading: imitating text written by a model that thinks differently is a weak signal at this size.
- **On-policy distillation jumps fast, then loses it.** By step 15 it is 43% of the way to the teacher, then falls back to near the start while its loss keeps going down (0.34 → 0.25 nats per token). The per-token loss and the task score part ways; one seed, so the timing is not settled.
- **The disagreement is concentrated:** the top 10% of tokens carry half the teacher–student KL. That is the signal on-policy distillation trains on.

## In the report

1. **Where the teacher disagrees**: a student solution shaded by per-token reverse KL, before and after training.
2. **Which works better?** Accuracy of all four, then the on-policy run's accuracy, loss and answer length as it trains.
