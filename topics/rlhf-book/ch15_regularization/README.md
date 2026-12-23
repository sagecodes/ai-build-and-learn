# Chapter 15: Regularization

**Book chapter:** *Regularization*
**Run:** `flyte run pipeline.py ch15_regularization`  ·  locally `python -m ch15_regularization.kl`

## The core idea

Chapter 14 let the policy chase a proxy reward model with nothing holding it back, and the true reward fell. The standard fix is the **KL penalty**: every rollout's reward becomes

```
proxy reward − β · KL(policy ‖ start)
```

so each nat the policy drifts from where it began has a price. β is a dial between "optimise the reward model" and "stay the model you were".

## How the code does it

[`kl.py`](kl.py) reuses chapter 14's setup. Skywork-Reward-V2-4B is the gold RM playing the humans. The proxy is a 0.5B RM trained on 2,000 of the gold RM's labels, and it agrees with gold on 76 to 79% of held-out pairs. The script runs GRPO for 100 steps at each of β = 0, 0.02, 0.1 and 0.3, with lr 3e-6. Rewards are in σ of the starting model's rewards, and 0 is the start model's average. It also looks at:

- **where the KL is spent**: an answer shaded token by token by `log π − log π_ref`, at the loosest and the tightest β.
- **two KL estimators** on the policy's own samples:
  - **k1** = `log(π/π_ref)`, the plain log-ratio.
  - **k3** = `π_ref/π − 1 − log(π_ref/π)`. It has the same expected value and is never negative.

## What it shows

The dial was run five times, and the run-to-run spread is part of the lesson:

```
          KL (nats, last third)                       gold (σ, last third)
  β       run 1   run 2   run 3   run 4   run 5       run 1   run 2   run 3   run 4   run 5
  0       111.8    95.2    31.3    33.8    46.4       −0.07   −0.07   +0.37   +0.43   +0.15
  0.02     18.9    24.4    11.2    10.6    14.5       +0.40   +0.04   +0.48   +0.48   +0.41
  0.1       3.6     3.6     3.4     3.1     2.9       +0.33   +0.32   +0.33   +0.33   +0.31
  0.3       1.7     1.8     1.6     1.5     2.0       +0.19   +0.17   +0.14   +0.16   +0.18
```

- **β = 0 is the wild card.** In two runs it ran 100+ nats from the start and ended below the start on gold: chapter 14's over-optimisation. In the other three it drifted 31 to 46 nats and still gained on gold (+0.37, +0.43, +0.15), though in run 5 most of its +1.67σ of proxy reward never reached gold. With no leash, where the policy ends up depends on which hole in the proxy it happens to find.
- **β = 0.1 is the steady one.** It lands at about 3 nats and +0.31 to +0.33σ every time. β = 0.02 beat it in four runs (+0.40, +0.48, +0.48, +0.41) and once collapsed to +0.04. A small β is a looser leash, and a looser leash gives a higher ceiling but more variance.
- **β = 0.3 is safe but leaves reward on the table**: 2 nats or less and about +0.17σ in every run.
- **Unpenalised answers can balloon.** In run 1, where β = 0 drifted 112 nats, its answers grew to 86 tokens against 41 at β = 0.3. In run 4, where it drifted 34, they stayed at 41.
- **KL is spent on a few tokens.** In every answer shown, the top 10% of tokens carry 39 to 88% of the drift, where an even spread would be 10%.
- **The two estimators agree only in expectation.** k1 is negative on 35 to 40% of tokens. On a few thousand correlated tokens, k1 and k3 can differ by more than their noise (0.041 vs 0.094 in run 3, 0.043 vs 0.110 in run 4, 0.074 vs 0.117 in run 5).

The report's "what to notice" text names a best β only when it clearly beats the rest on that run's own noise. That noise comes from the step-to-step spread, which understates the run-to-run spread above, so treat a single run's winner with suspicion.

## In the report

1. **The dial**: proxy and gold reward against KL for every β, by step and as a summary table, with a story computed from the runs.
2. **Where the KL is spent**: one answer from the loosest and one from the tightest run, every token shaded by its log-ratio (hover for the number).
3. **Estimating KL from samples**: k1 and k3 per token, side by side.
