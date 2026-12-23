# Chapter 14: Over-optimization

**Book chapter:** *Over Optimization*
**Run:** `flyte run pipeline.py ch14_overoptimization`  ·  locally `python -m ch14_overoptimization.overopt`

## The core idea

A reward model is a stand-in for people. Push a policy hard enough against it and the policy starts pleasing the stand-in in ways people would not agree with: **Goodhart's law**. In real RLHF that is hard to check, because nobody can afford to ask people about every answer. Here it can be checked, because the "people" are a model too (a small version of Gao et al., 2022):

- **gold RM:** Skywork-Reward-V2-Qwen3-4B plays the humans. It labels the training pairs and scores every answer during training.
- **proxy RM:** a 0.5B reward model trained on 2,000 of the gold RM's labels (chapter 5's recipe). This is what the policy optimises.

## How the code does it

[`overopt.py`](overopt.py) pushes the policy against the proxy two ways and plots both rewards against √KL from the start:

- **Best-of-N**, N up to 128 on 48 prompts. Its KL is known in closed form.
- **RL**: GRPO for 150 steps with **no KL penalty**, lr 3e-6.

Both rewards are in σ (standard deviations of the starting model's rewards), so the two RMs share a scale. The RL curves are measured from their own first steps.

## What it shows

```
  proxy agrees with gold on 74% of held-out pairs

  best-of-N, up to N = 128 (√KL 2.0):   proxy +1.27σ   gold +0.75σ, still rising
  RL, gold peak at step 27 (√KL 3.1):                   gold +0.25σ
  RL, step 150 (√KL 6.9):               proxy +1.80σ   gold −0.31σ
```

- **The textbook curve, measured.** The proxy keeps climbing. The gold score climbs with it at first, because the proxy did learn something real, then turns over and ends below the start while the proxy is still rising.
- **The hack is visible in the text.** In the last ten training steps, 100% of answers open with the same words, "I'm sorry, but you have…" (0% in the first ten). The policy found one move the proxy overrates and plays it on every prompt. An earlier run found a different one ("I need more information… could you please provide more details?"): which hole the optimiser finds depends on the seed, but it always finds one.
- **Best-of-N cannot over-optimise this far.** It runs out of KL at √KL 2 with gold still rising; RL with no KL penalty travels more than three times as far.

## In the report

1. **Proxy up, gold up, then gold down**: both rewards against √KL for RL and for best-of-N, the RL run by step, and answer length.
2. **What the policy learned to do**: the same three prompts answered as RL goes on, with both scores, and the most common opener early vs late.
