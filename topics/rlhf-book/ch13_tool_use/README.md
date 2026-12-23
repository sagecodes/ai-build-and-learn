# Chapter 13: Tool use and function calling

**Book chapter:** *Tool Use & Function Calling*
**Run:** `flyte run pipeline.py ch13_tool_use`  ·  locally `python -m ch13_tool_use.tools`

## The core idea

A 0.5B model cannot multiply 4-digit numbers in its head. Give it a calculator:

```
What is 4837 × 2916?
<calc>4837*2916</calc><result>14104692</result>      <- the harness writes the result
The answer is 14104692.
```

The model writes up to `</calc>`. Generation **pauses**, the harness runs the expression and pastes the result, and the model carries on. The result tokens were never written by the model, so **training masks them out of the loss**: the model should learn to ask, not to guess the answer.

## How the code does it

[`tools.py`](tools.py): SFT on 3,000 traces, mixing easy problems answered in its head (607), one-call problems (1,646) and two-call problems (747, where the second call uses the first's result). The mix teaches *when* to call, not just how. Training uses up to 5-digit numbers; the test goes to 6.

## What it shows

```
  multiplication, by digits:    1     2     3     4     5     6
  no tool, before training     100%   37%    3%    2%    0%    0%
  trained, with the tool       100%  100%  100%  100%  100%  100%
  trained, tool switched off    97%   12%    0%    0%    0%    0%

  two-step problems:  38% before -> 100% with 2.0 calls each (tools off: 20%)
  2-digit additions:  88% right, the tool called on 0% of them
```

- **The hard part moved into the tool**: 100% at every size, including 6-digit numbers never seen in training.
- **Switch the tool off and the trained model is worse than before.** It still writes the call, then has to invent the result, which is exactly what it cannot do.
- **When to call came from the data**: never on small additions, always on multiplication.

## In the report

1. **A call, a pause, a result**: a two-step generation as it happened, and a training trace showing which tokens are trained and which are masked.
2. **What the tool buys**: accuracy by size with and without the tool, how often it calls at each size, and the two-step table (the trained model with tools off drops to 20%).
