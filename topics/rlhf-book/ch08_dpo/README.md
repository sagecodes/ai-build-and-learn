# Chapter 8: Direct alignment algorithms

**Book chapter:** *Direct Alignment Algorithms*
**Run:** `flyte run pipeline.py ch08_dpo`  ·  locally `python -m ch08_dpo.dpo`

## The core idea

**DPO** (direct preference optimization) skips the reward model and the RL loop and trains the policy straight on preference pairs, with one loss:

```
loss = −log σ( β · [ (log π(chosen) − log π_ref(chosen)) − (log π(rejected) − log π_ref(rejected)) ] )
```

The bracket is a reward in disguise: `β · log(π / π_ref)` is the reward the policy *implies* for an answer, and the loss is chapter 5's Bradley–Terry loss on it. So DPO is still learning a reward model, just one stored in the policy's own probabilities.

## How the code does it

[`dpo.py`](dpo.py), all from Qwen2.5-0.5B-Instruct at lr 1e-6. Answers are judged by Skywork-Reward-V2-1.7B on 128 held-out prompts, a different and bigger reward model from the one that labels the online pairs.

1. **Offline DPO** on 3,000 UltraFeedback pairs at β = 0.1, tracking the held-out log-probs of the chosen and rejected answers.
2. **The β dial**: 1,600 pairs at β = 0.01, 0.1 and 0.5.
3. **Offline vs online**, with the same number of pairs. Offline pairs are fixed UltraFeedback answers written by other models. Online pairs are two answers sampled from the policy itself, labelled by Skywork-Reward-V2-0.6B, over two rounds.

## What it shows

**Both answers fall** (held-out log-prob change from the start)

```
  step       chosen   rejected   implicit-reward accuracy
     0        +0.0      +0.0            46%
    25        −2.5      −3.7            62%
   187        −4.3      −8.1            68%
```

- **The loss only sees the gap.** It happily makes the chosen answer *less* likely, as long as the rejected one falls faster. This is the "likelihood displacement" the chapter warns about: probability leaves both answers in the data and goes somewhere else.
- **Per-token credit for free:** the implicit reward is a sum of per-token log-ratios, and the top 10% of tokens carry 46% of it.

**The β dial** (judge reward, start −2.14, each ±0.38)

```
  β       KL (nats)   judge    length
  0.01      3.3       −1.77     239
  0.1       0.9       −1.84     245
  0.5       0.5       −1.88     236
```

- **Lower β moves the policy further**, as a KL penalty should. The judge reward drifts up as β falls, but the whole spread is inside the noise: this run can tell the β values apart on how far they moved, not on quality.
- Length barely changes with β, so what the policy learned from these pairs is not just "write more".

**Offline vs online** (judge reward after the same number of pairs, ±0.50 on the gap)

```
  pairs     online    offline
   680      −2.08      −2.10
  1,350     −1.63      −2.20
```

- **Online is ahead on the point estimate, but within noise.** The chapter's argument is that on-policy pairs are about the answers *this* policy gives, which is why current recipes generate preference data from the policy itself. Showing that cleanly would take more pairs or more seeds than this run has. An earlier run looked the same: −1.57 vs −2.03.
- Online answers got shorter (213 vs 244 tokens), so its lead is not length.

## In the report

1. **What DPO does to the two answers**: chosen and rejected log-probs during training, and an answer shaded token by token by its implicit reward.
2. **The β dial**: KL, judge reward and length for each β.
3. **Offline vs online preference data**: judge reward against pairs seen, for both.
4. **What the answers look like**: one held-out prompt answered by each model.
