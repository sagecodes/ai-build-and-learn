# Chapter 6: Reinforcement learning

**Book chapter:** *Reinforcement Learning (i.e. Policy Gradient Algorithms)*
**Run:** `flyte run pipeline.py ch06_policy_gradient`  ·  locally `python -m ch06_policy_gradient.pg`

## The core idea

The model writes answers, a reward model (chapter 5) scores them, and RL makes the high-scoring answers more likely. Every token's log-probability gets nudged by its **advantage**: how much better than expected its answer turned out. A KL penalty (β) charges for every nat the policy drifts from where it started.

The four classic algorithms share everything except how they compute the advantage:

```
  REINFORCE   R − b                         b = running average reward
  RLOO        R − mean(the other answers to the same prompt)
  GRPO        (R − mean(group)) / std(group)
  PPO         per token, from a learned value model (the critic) via GAE
```

## How the code does it

[`pg.py`](pg.py) runs all four through one shared loop, [`rl.py`](../rl.py): sample, score, compute advantages, a clipped update, a KL penalty. Qwen2.5-0.5B-Instruct with a "be brief" system prompt, Skywork-Reward-V2-Qwen3-0.6B as the reward, 60 steps × 16 prompts × 4 answers, β = 0.05, lr 1e-6. Sampling runs on a bf16 copy of the policy that is synced after every step.

## What it shows

```
  start reward −3.33           last-third reward    KL (nats)   length
  REINFORCE                         −1.91             5.2         61
  RLOO                              −1.90             3.9         73
  GRPO                              −1.67             3.9         74
  PPO                               −2.82             2.3         59
```

- **GRPO ends highest**, and gains the most reward per nat of KL (0.43, against PPO's 0.22). One seed each, so the ordering of REINFORCE, RLOO and GRPO is not settled.
- **PPO gains least.** Its critic starts from nothing (value loss 0.43 → 0.20) and its per-token advantages are mostly noise until the critic predicts well; in 60 steps it never catches up. That is the price of per-token credit, and part of why critic-free methods took over for language models.
- **One update, token by token:** only 56% of tokens moved the way their own advantage said. One step updates weights shared by all 64 answers, so any single token's move is mostly a side effect of the other answers' pushes. Tokens the model was sure of (p > 0.9) moved 0.001 nats on average; tokens where it had a real choice (p < 0.5) moved 0.048. The update lands on the choices.
- **Length does not grow** (64 → 67 tokens on average), even though this reward model likes longer answers; probably the "be brief" prompt plus the KL penalty. Chapter 14 removes the leash.

## In the report

1. **One update, up close**: the four advantages on the same four answers, then each algorithm's first update token by token, shaded by advantage and by how far each log-prob actually moved.
2. **Training**: reward, KL, length and the share of clipped tokens per algorithm, a summary table, and a story computed from the runs.
3. **After training**: the last update of each run, and the same prompts answered as GRPO trains.
