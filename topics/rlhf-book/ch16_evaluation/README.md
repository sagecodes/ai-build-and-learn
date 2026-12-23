# Chapter 16: Evaluation

**Book chapter:** *Evaluation*
**Run:** `flyte run pipeline.py ch16_evaluation`  ·  locally `python -m ch16_evaluation.evaluation`

## The core idea

A benchmark score is a property of **model + prompt + parser**, not of the model alone. Change how you ask, or how you read the answer, and the number moves, sometimes by more than the gap between models. And a score only means something if the model has not seen the test.

## How the code does it

[`evaluation.py`](evaluation.py) has two parts.

**Part 1, formatting.** Three models (Qwen2.5-0.5B base, 0.5B-Instruct, 1.5B-Instruct) on the same 300 ARC-Challenge questions, scored six common ways:

| Format | How it scores |
|---|---|
| letter, 0-shot | log-prob of " A"/" B"/... after "Answer:" (the MMLU-style harness) |
| letter, 5-shot | the same, after five solved examples |
| cloze | length-normalised log-prob of each answer's *text*, no letters shown |
| chat, strict | chat template, the model writes freely; only "Answer: X" counts |
| chat, lenient | the same generations; the first standalone A-D letter counts |
| chat, 5-shot | chat template with five solved examples as earlier turns |

**Part 2, contamination (Min-K% probability).** The average log-prob of the 20% least likely tokens of each GSM8K test question, compared with the same question with every number changed. A memorised question has few surprising tokens. Changed numbers are also just less ordinary, so a **control** changes the changed question again: whatever the original wins by beyond that is the evidence.

## What it shows

```
                         letter 0  letter 5  cloze  strict  lenient  chat 5
  Qwen2.5-0.5B (base)       61%      58%      33%     2%      43%      0%
  Qwen2.5-0.5B-Instruct     57%      58%      34%    18%      51%     50%
  Qwen2.5-1.5B-Instruct     80%      78%      46%    71%      78%     81%
```

- **The spread within one model (up to 60 points) is bigger than the gap between the best and worst model (23 points).**
- **Strict vs lenient parsing alone** moves the base model from 2% to 43% on the *same* generations.
- Both 0.5B models score best through log-probs; the 1.5B scores about the same either way. Comparing a base and a chat model in only one format would favour one side.

```
  contamination:                original beats changed   changed beats twice-changed
  Qwen2.5-0.5B (base)                  68%                        57%
  Qwen2.5-0.5B-Instruct                72%                        57%
```

- Most of the original's advantage is just its more ordinary numbers (the control wins 57% too), but an excess of 11 to 15 points remains: **weak evidence** these models saw GSM8K-like text in training. The probe is a statistical hint, not a proof.

## In the report

1. **One model, six scores**: the format grid as grouped bars with each model's spread, and one question answered in the chat format, parsed strictly and leniently.
2. **Has it seen the test?** Min-K% log-probs for original, changed and twice-changed questions, with the win rates against the control.
