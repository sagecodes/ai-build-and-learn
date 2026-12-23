# Chapter 7: Reasoning and RL with verifiable rewards

**Book chapter:** *Reasoning Training and Inference-Time Scaling*
**Run:** `flyte run pipeline.py ch07_rlvr`  ·  locally `python -m ch07_rlvr.rlvr`

## The core idea

For maths there is something better than a reward model: **check the answer**. The reward is 1 if the final number matches the answer key, 0 otherwise. Nothing learned to fool, no human labels. This is the recipe behind the reasoning models (o1, DeepSeek-R1), here at toy scale.

With GRPO, each problem gets a group of attempts and each attempt's advantage is `(score − group mean) / group std`. When all attempts agree, all right or all wrong, every advantage is zero and the problem teaches nothing.

## How the code does it

[`rlvr.py`](rlvr.py): Qwen2.5-0.5B-Instruct on GSM8K, GRPO with 8 attempts per problem, 8 problems per step, 100 steps, temperature 0.7, lr 2e-6, **no KL penalty** (β = 0, the usual RLVR choice). It tracks greedy accuracy on 300 held-out problems, the share of groups with no signal, per-token entropy, and pass@k (k up to 32) on 64 problems before and after.

## What it shows

```
  greedy accuracy    29% -> 43% at step 30 -> 30% at step 100
  entropy            0.52 -> 0.08 nats per token  (7x lower)
  pass@1             25% -> 29%
  pass@32            91% -> 75%
  problems solved at least once (of 64):  58 -> 48   (+2 new, −12 lost)
```

- **The accuracy curve hides a collapse.** Accuracy climbs for 30 steps and then gives nearly all of it back. The entropy chart says why: with no KL penalty nothing holds the policy near its start, so it commits ever harder to what was rewarded early and its eight attempts become eight copies of one. Copies that are wrong together teach nothing. This is **entropy collapse**, and it is why recipes add a KL penalty, entropy bonuses, DAPO's clip-higher, or temperature schedules.
- **RL sharpens, it does not expand.** pass@1 goes up a little while pass@32 falls 16 points: RL concentrated probability on solutions the model could already find and lost some it used to find sometimes. Of the 6 problems never solved before, 4 are still never solved; 21 of the 23 problems that improved were already solved sometimes.
- **Zero-signal groups** start at 36% (mostly all wrong), fall as the model learns, then rise to 49% late in training as the collapsed attempts agree with each other.

## In the report

1. **Eight attempts, one advantage each**: groups from the first training step, then held-out accuracy, zero-signal batches, answer length and entropy over training, with the collapse story computed from the curves.
2. **Does RL teach new solutions, or sharpen old ones?** pass@k before and after, every held-out problem before vs after, and one problem's attempts on each side.
