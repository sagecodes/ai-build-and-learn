# RL post-training Qwen4-35B-A3B with GRPO, on a DGX Spark

GRPO on Countdown puzzles with a LoRA on the FP8 checkpoint, end to end on Flyte: vLLM
picks the puzzles worth learning from, the trainer runs GRPO, then vLLM serves the result
next to the base model for a held-out evaluation and a side-by-side chat.

## The task

> Using each of the numbers [6, 2, 1, 7, 10, 2] exactly once, and only + - * / and
> parentheses, write an expression that equals 117.

(One answer: `(1 + (2 * 6 - 2)) * 10 + 7`.)

The reward is a program, not a judge: parse `<answer>...</answer>`, check the numbers used,
evaluate exactly (fractions). 1 or 0, nothing to game. Puzzles are generated from a random
expression tree, so every one is solvable.

Qwen4 is strong here even with thinking off: on 4-number puzzles it is right 91% of the time.
Almost all of its failures are running out of tokens mid-search (78 of 384 attempts never
reached an answer; only 9 gave a wrong expression). So the demo uses 5 to 7 numbers and one
768-token budget everywhere: RL has to make the model **search more efficiently**, not learn
arithmetic.

## GRPO in one paragraph

For each puzzle, sample a group of G = 8 answers from the current model and reward each.
The advantage of an answer is its reward minus the group mean, divided by the group's std:
no value network. Then push up the log-probability of every token in the above-average
answers and down in the below-average ones. A group where every answer scores the same has
zero advantage and teaches nothing, which is why step 1 exists.

## Pipeline

```
rl (Flyte, pipeline.py)
  filter_learnable  vLLM samples 8 answers per puzzle; keep pass rates in [0.1, 0.75]   [CPU]
  stop vLLM         one GPU: the trainer needs 59 GiB of the pool
  grpo              LoRA on the FP8 base, rollouts with HF generate, on-policy updates   [GPU]
serve_adapter.py    redeploy vLLM: base + the GRPO adapter
evaluate.py         held-out puzzles (another seed): pass rate, tokens, how attempts fail
chat_app.py         Gradio, base vs GRPO side by side
```

```bash
python run.py --smoke        # 64 puzzles, 2 steps, 30 eval puzzles
python run.py                # the real thing
python run.py --skip-train <rl-run>
```

Training details (`grpo` in `pipeline.py`):

- rollouts: one `generate` call per puzzle with the prompt repeated G times. Every sequence
  in the batch has the same prompt length, so there is no padding, which matters for the
  Gated DeltaNet layers (padding would leak into their recurrent state)
- loss: token-level policy gradient, `-(A * sum log p) / total tokens`, one update per batch.
  Fully on-policy, so the PPO ratio is 1 and clipping never triggers; no KL term
- LoRA r = 16 on the same BF16 projections as `../finetune`

The report shows the reward and answer-length curves live, plus a slider through the run:
for each step, three answers from one group with their reward and advantage.

## Results

Full run, 2026-12-08: 40 GRPO steps, LoRA r=16, 4.5 h on one Spark (run `rp64mdtk`), scored on
150 held-out puzzles × 4 samples, thinking off for both (evaluation `r85q56vf`):

| | base | GRPO |
| --- | --- | --- |
| 5 numbers | 56% | 70% |
| 6 numbers | 36% | 57% |
| 7 numbers | 32% | 49% |
| **all** | **42%** | **59%** |
| mean tokens per answer | 623 | 560 |
| ran out of the 768-token budget | 55% | 41% |
| wrong value or wrong numbers | 4% | 0% |

The gain is biggest on the hardest puzzles (+17 points at 7 numbers). Nearly all of it comes
from one behaviour change: the base model usually knows a valid expression when it reaches one,
but it searches at length and runs out of tokens before writing `<answer>`. GRPO only ever saw a
0 or a 1, and it learned to commit sooner (answers 10% shorter, budget overruns down from 55% to
41%), while the answers it does give never break the rules. Training reward moved the same way,
by 10-step block: 0.37, 0.41, 0.52, 0.56.

What the run cost: each step samples 4 puzzles × 8 answers with vLLM (about 80 tok/s per
stream) and then trains on them, about 5.5 min per step. Generation dominates.
