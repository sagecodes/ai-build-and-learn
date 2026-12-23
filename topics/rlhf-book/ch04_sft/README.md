# Chapter 4: Instruction fine-tuning

**Book chapter:** *Instruction Fine-Tuning*
**Run:** `flyte run pipeline.py ch04_sft`  ·  locally `python -m ch04_sft.sft`

## The core idea

A pretrained model continues text. Ask it a question and it may answer, or write three more questions, or carry on forever. **Instruction tuning** (supervised fine-tuning, SFT) fixes that by training on conversations written in a **chat template**, with the ordinary next-token loss applied only to the assistant's reply:

```
<|user|>
How do I boil an egg?<|end|>
<|assistant|>
Put the egg in boiling water for ...<|end|>      <- loss only here, including the <|end|>
```

The model learns two things at once: the **content** of a good reply, and the **format** of a turn, above all *when to stop*. That last `<|end|>` is the token that turns a text continuer into something that takes turns.

## The catch, and the trick

Today's "base" models have already seen chat data in pretraining. Qwen2.5-0.5B answers sensibly in its own `<|im_start|>` template before any fine-tuning, so there is nothing left to watch it learn. So this project gives the model a template it has **never seen**: three brand-new tokens, `<|user|>`, `<|assistant|>` and `<|end|>`. Now the format really is learned from nothing.

## How the code does it

[`sft.py`](sft.py) is a plain PyTorch loop on 3,000 human-written conversations from [no_robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots).

- `add_template()` adds the three tokens, initialised to the mean embedding.
- **The new tokens get their own learning rate.** Adam moves each weight by roughly the learning rate per step, whatever the gradient, so at the usual 2e-5 the `<|end|>` row would take thousands of steps to become a confident token (17.8 to 15.1 nats after 25 steps). Raising the global rate to 1e-4 fixes that but hurts the content loss (2.43 to 2.70). The fix: a separate 3-row `delta` parameter, added to the embedding and the output layer through forward hooks, trained at 1e-3. `<|end|>` drops to 1.9 nats by step 10, and the rest of the model trains normally.
- The loss mask (`lm.pad_batch`) covers only the reply tokens.
- "Does it stop?" is measured with a 320-token budget, and the report draws the share of *human* answers that fit in that budget as a reference line, since some human answers are longer than any cap.

## What it shows

```
2,843 conversations x 2 epochs = 355 steps

  loss on <|end|>      18.1 -> 1.2 nats      (a one-in-75-million guess -> near certain)
  loss on content      3.72 -> 2.47 by step 5, then flat (2.54 at the end: slight overfit)
```

Format and content learn on different clocks. The content loss drops once, in the first five steps, as the model learns to read the new template, and then hardly moves: it already knew how to write. The `<|end|>` token takes a few dozen steps (still 17.5 nats at step 5, 2.7 by step 20, 1.2 by step 40), because that is the part of a turn it really did not know.

**How many examples does it take?** (scored by a public reward model, Skywork-Reward-V2-Qwen3-0.6B, on 64 held-out prompts, sampled at temperature 0.7 with a 300-token cap)

```
                                     reward   ends its own turn
  base, new template, no SFT         -10.23        31%
  SFT on    100 conversations         -5.71        34%
  SFT on    300                       -2.94        81%
  SFT on  1,000                       -2.99        84%
  SFT on  3,000                       -2.62        91%
  base in Qwen's own template         -5.94        44%   (the template it already knows)
  Qwen2.5-0.5B-Instruct               -0.99        55%   (the lab's full post-training)
```

- **By 300 examples, the format is there.** Reward jumps from -5.7 to -2.9 and turn-ending from 34% to 81%; the next 2,700 examples add almost nothing. This is the LIMA idea: a few hundred examples teach the format.
- **300 already beats the base model in the template it knows** (-2.9 vs -5.9): pretraining taught it the template but not much about how to answer. 100 examples is not enough (-5.7, within noise of -5.9).
- **SFT alone does not reach Instruct** (-2.6 vs -1.0). The gap is the rest of post-training: more data, preference tuning and RL, the rest of the book.
- One seed and 64 prompts, so differences under about half a point (300 vs 1,000 vs 3,000) are noise.

## In the report

1. **The template, token by token**: one training conversation with the masked prompt greyed out and every reply token shaded by its loss.
2. **Learning curves**: end-token loss vs content loss, and the stop rate against the human reference line.
3. **P(end) strips**: the probability of `<|end|>` at every position of a held-out reply, before and after. Before, there is none anywhere; after, almost all of it sits at the true end.
4. **Which tokens got easier**: the same reply shaded by loss, before and after. `<|end|>` and the opening go from red to invisible; the words carrying this answer's content stay red.
5. **The reel**: the same prompts answered greedily at each checkpoint, from rambling to a reply that stops.
6. **The size sweep**: the table above as bars, with a story written from the measured numbers.
