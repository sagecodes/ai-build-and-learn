# Chapter 9: Rejection sampling

**Book chapter:** *Rejection Sampling*
**Run:** `flyte run pipeline.py ch09_rejection_sampling`  ·  locally `python -m ch09_rejection_sampling.rejection`

## The core idea

The simplest use of a reward model: **sample several answers and keep the best**.

- At inference that is **best-of-N** (BoN), no training at all. Its KL from the base model has a closed form, `log N − (N−1)/N`.
- For training it is **rejection sampling**: best-of-N on many prompts, then fine-tune the model on the winners (plain SFT, chapter 4), so one answer becomes as good as the best of several.

## How the code does it

[`rejection.py`](rejection.py): Qwen2.5-0.5B-Instruct with chapter 6's "be brief" system prompt. Answers are picked by Skywork-Reward-V2-0.6B (the **proxy**) and also scored by its 1.7B sibling (the **judge**), which never picks anything.

- **Best-of-N:** 64 answers to each of 64 prompts. The expected best of N for every smaller N is computed exactly from those 64, with no extra sampling.
- **Rejection sampling:** two rounds, each one sampling 8 answers to 1,000 new prompts at temperature 0.7, keeping one per prompt and fine-tuning for one epoch at lr 5e-6.
- **The control** keeps a *random* one of the 8 instead of the best. Both lines are trained on the model's own answers, so the gap between them is what the selection alone is worth.

Getting the training settings right mattered. The first version sampled training answers at temperature 1.0 (the model is evaluated at 0.7) and fine-tuned at lr 1e-6. There, best and control ended within noise of each other, and round 2 made both worse than the start.

## What it shows

**Best-of-N** (64 prompts)

```
  N                    1      2      4      8     16     32     64
  proxy of the pick  −2.98  −1.92  −1.12  −0.49  +0.04  +0.48  +0.85
  judge of the pick  −4.59  −3.50  −2.71  −2.15  −1.69  −1.25  −0.83
  KL (nats)           0.0    0.2    0.6    1.2    1.8    2.5    3.2
```

- **Each doubling of N buys less** (+1.05, +0.80, … +0.37 on the proxy): the maximum of a bell curve grows slowly, while the KL keeps climbing.
- **The judge agrees** almost exactly (+3.76 against the proxy's +3.83 from N = 1 to 64). At this much selection the proxy's picks are genuinely better answers. Chapter 14 selects far harder, and that is where the two split.

**Rejection sampling** (judge reward of one answer, on 128 held-out prompts, change from the start ± one standard error)

```
                         round 1          round 2         length
  best of 8           +0.25 ± 0.26     +0.57 ± 0.26     44 -> 63
  random of 8         +0.04 ± 0.25     −0.00 ± 0.26     44 -> 54
  selection alone     +0.21 ± 0.25     +0.57 ± 0.24
```

- **After two rounds the selection is a real gap** (+0.57, more than twice the noise); after one round it is not yet. The random-pick control barely moves: self-training on its own samples is neither the gain nor a cost here.
- **One trained answer gets 23% of best-of-8's gain** (+2.44 on the judge): one answer now does part of what eight did.
- The trained answers also grew longer. Chapter 5 found that Skywork's rewards rise with length, so part of the gain may be length.
- An earlier run with the same settings measured the selection at +1.04 ± 0.26. The effect is real; its size varies between runs.

## In the report

1. **Best-of-N**: 64 answers to one prompt ranked by the proxy, with the judge's score beside each; then proxy and judge reward of the pick, the KL cost, and the pick's length against N.
2. **Rejection sampling fine-tuning**: the judge reward of one answer after each round for best and control (with "start + best-of-8's gain" as a dashed line), the score tables, and what each round kept.
