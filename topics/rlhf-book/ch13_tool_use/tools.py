"""Chapter 13: tool use, a calculator the model learns to call.

A 0.5B model cannot multiply 4-digit numbers in its head. Give it a tool:

    What is 4837 × 2916?
    <calc>4837*2916</calc><result>14104692</result>
    The answer is 14104692.

The model writes everything up to </calc>. Generation then PAUSES, the harness runs the
expression, pastes <result>...</result> into the text, and the model carries on. The
result tokens were never written by the model, so training masks them out of the loss.

Training data mixes easy problems answered in its head (no tool) with hard ones that use
it, so the model has to learn WHEN to call, not just how. Two-step problems need two calls,
the second using the first's result.

    python -m ch13_tool_use.tools            # about 20 minutes
"""

from __future__ import annotations

import argparse
import logging
import random
import re

import lm
import report as R
from ch04_sft.sft import train as sft_train

log = logging.getLogger(__name__)

CALL = re.compile(r"<calc>(.*?)</calc>", re.S)
SAFE = re.compile(r"^[\d\s+\-*/().]+$")
SYSTEM = ("You can use a calculator: write <calc>expression</calc> and the result will appear. "
          "Finish with 'The answer is N.'")


def calc(expr: str) -> str:
    expr = expr.replace("×", "*").replace("x", "*").strip()
    if not SAFE.match(expr) or len(expr) > 60:
        return "error"
    try:
        v = eval(expr, {"__builtins__": {}}, {})  # noqa: S307 - digits and operators only, checked above
    except Exception:  # noqa: BLE001
        return "error"
    return str(int(v)) if float(v).is_integer() else f"{v:.4f}"


def problem(rng: random.Random, digits: int, two_step: bool = False, op: str | None = None):
    """(question, answer, ideal trace). Easy (<= 2 digits) are solved in the head."""
    a, b = rng.randint(10 ** (digits - 1), 10 ** digits - 1), rng.randint(10 ** (digits - 1), 10 ** digits - 1)
    op = op or rng.choice(["+", "-", "*"])
    word = {"+": "plus", "-": "minus", "*": "times"}[op]
    val = eval(f"{a}{op}{b}")  # noqa: S307
    if two_step:
        c = rng.randint(10 ** (digits - 1), 10 ** digits - 1)
        op2 = rng.choice(["+", "-", "*"])
        val2 = eval(f"({val}){op2}{c}")  # noqa: S307
        word2 = {"+": "add", "-": "subtract", "*": "multiply the result by"}[op2]
        q = f"Compute {a} {word} {b}, then {word2} {c}."
        trace = (f"First, <calc>{a}{op}{b}</calc><result>{val}</result>. "
                 f"Then <calc>{val}{op2}{c}</calc><result>{val2}</result>. The answer is {val2}.")
        return q, str(val2), trace
    q = rng.choice([f"What is {a} {word} {b}?", f"Calculate {a} {word} {b}.", f"How much is {a} {word} {b}?"])
    if digits <= 2 and op != "*":
        trace = f"{a} {op} {b} = {val}. The answer is {val}."
    else:
        trace = f"<calc>{a}{op}{b}</calc><result>{val}</result>. The answer is {val}."
    return q, str(val), trace


def encode_trace(tok, q, trace):
    """(prompt_ids, completion_ids, loss_mask). The mask is 0 on <result>...</result>:
    those tokens come from the tool, not the model."""
    p = tok(lm.chat(tok, q, SYSTEM), add_special_tokens=False).input_ids
    ids, mask = [], []
    pos = 0
    for m in re.finditer(r"<result>.*?</result>", trace):
        before = tok(trace[pos:m.start()], add_special_tokens=False).input_ids
        res = tok(m.group(0), add_special_tokens=False).input_ids
        ids += before + res
        mask += [1] * len(before) + [0] * len(res)
        pos = m.end()
    tail = tok(trace[pos:] + "<|im_end|>", add_special_tokens=False).input_ids
    ids += tail
    mask += [1] * len(tail)
    return p, ids, mask


def run_with_tools(model, tok, questions, use_tools: bool = True, max_calls: int = 3, max_new: int = 120,
                   execute: bool = True):
    """Generate; every time a sequence ends with </calc>, run the tool, paste the result,
    and continue. Returns per question: (full text, tool calls made, segments) where
    segments = [(text, 'model' | 'tool')] for the replay. use_tools=False drops the tool
    system prompt (the untrained model has never heard of it); execute=False keeps the
    prompt but never runs a call, so whatever follows </calc> is the model's own guess."""
    prompts = [lm.chat(tok, q, SYSTEM if use_tools else None) for q in questions]
    done = [False] * len(prompts)
    texts = [""] * len(prompts)
    segs = [[] for _ in prompts]
    calls = [0] * len(prompts)
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    for _ in range(max_calls + 1):
        todo = [i for i in range(len(prompts)) if not done[i]]
        if not todo:
            break
        enc = tok([prompts[i] + texts[i] for i in todo], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(lm.DEVICE)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=[stop, tok.eos_token_id],
                             pad_token_id=tok.pad_token_id, stop_strings=["</calc>"] if use_tools and execute else None,
                             tokenizer=tok)
        for j, i in enumerate(todo):
            new = tok.decode(out[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            # The stop fires on a token, and BPE can merge "</calc>" with what follows
            # (measured: the second call ended in "</calc><"), so cut at the tag itself.
            called = use_tools and execute and "</calc>" in new and calls[i] < max_calls
            if called:
                new = new[:new.rindex("</calc>") + len("</calc>")]
            texts[i] += new
            segs[i].append((new, "model"))
            if called:
                expr = CALL.findall(new)[-1] if CALL.findall(new) else ""
                res = f"<result>{calc(expr)}</result>"
                texts[i] += res
                segs[i].append((res, "tool"))
                calls[i] += 1
            else:
                done[i] = True
    return list(zip(texts, calls, segs))


def answer_of(text: str) -> str | None:
    m = re.findall(r"answer is\s*(-?[\d,]+)", text)
    if m:
        return m[-1].replace(",", "")
    nums = re.findall(r"-?\d[\d,]*", text)
    return nums[-1].replace(",", "") if nums else None


def replay_frames(q, segs):
    """Generation as it happened: each frame adds the next chunk, model or tool."""
    frames, caps, acc = [], [], ""
    for k, (t, who) in enumerate(segs):
        col = R.BLUE if who == "model" else R.ORANGE
        acc += f'<span style="background:{R._mix(col, .35)};border-radius:3px">{R.esc(t)}</span>'
        frames.append(f'<div class="chat"><div class="u">👤 {R.esc(q)}</div><div class="a">🤖 {acc}</div></div>')
        caps.append(("the model writes, and stops at </calc>" if t.rstrip().endswith("</calc>") else "the model writes")
                    if who == "model" else "generation paused: the harness ran the expression and pasted the result")
    return frames, caps


def _span(vals) -> str:
    lo, hi = min(vals), max(vals)
    return f"{lo:.0f}%" if round(lo) == round(hi) else f"{lo:.0f}-{hi:.0f}%"


def tool_story(acc0, accn, acc1, add1, rate1) -> str:
    """The verdict, from the measured numbers."""
    big = [d for d, _ in acc0 if d >= 3]
    a0 = {d: a for d, a in acc0}
    an = {d: a for d, a in accn}
    a1 = {d: a for d, a in acc1}
    out = [f"without a tool, multiplication falls from {a0[1]:.0f}% at 1 digit to {a0[big[-1]]:.0f}% at {big[-1]} digits. "
           f"With the tool the trained model gets {_span(a1.values())} at every size, "
           f"including {max(a1):d}-digit numbers it never saw in training (training stopped at 5): the hard part "
           "moved into the tool."]
    out.append(f"The same trained model with the tool switched off scores {an[big[-1]]:.0f}% at {big[-1]} digits: it "
               "still writes the call, then has to invent the result, which is exactly what it cannot do.")
    out.append(f"It calls on {add1[1]:.0f}% of small additions and {_span([r for _, r in rate1])} of "
               "multiplications: when to call came from the training data.")
    return " ".join(out)


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--test-per-level", type=int, default=60)
    args = ap.parse_args(argv)
    lm.guard()
    title = "<h2>Chapter 13: Tool use and function calling</h2>"
    R.set_live_title(title)
    tok = lm.tokenizer(lm.INSTRUCT)
    rng = random.Random(0)
    data, mix = [], {"in its head": 0, "one call": 0, "two calls": 0}
    for _ in range(args.train):
        two = rng.random() < 0.25
        d = rng.randint(1, 5) if not two else rng.randint(2, 4)
        q, a, trace = problem(rng, d, two)
        mix["two calls" if two else ("one call" if "<calc>" in trace else "in its head")] += 1
        p, c, mask = encode_trace(tok, q, trace)
        data.append((p, c, mask))
    print(f"{len(data)} training traces: {mix}")

    levels = [1, 2, 3, 4, 5, 6]
    trng = random.Random(99)
    # Multiplication for the size test: addition can be done digit by digit even at 6
    # digits (the start model got 50-67% of mixed 4-6 digit problems), multiplication cannot.
    test = {d: [problem(trng, d, op="*") for _ in range(args.test_per_level)] for d in levels}
    test_add = [problem(trng, 2, op="+") for _ in range(args.test_per_level)]
    test2 = [problem(trng, 3, True) for _ in range(args.test_per_level)]

    def score(model, use_tools, execute=True):
        acc, rate = [], []
        run = lambda qs: run_with_tools(model, tok, qs, use_tools, execute=execute)  # noqa: E731
        for d in levels:
            res = run([q for q, _, _ in test[d]])
            acc.append((d, 100 * sum(answer_of(t) == a for (t, _, _), (_, a, _) in zip(res, test[d])) / len(res)))
            rate.append((d, 100 * sum(c > 0 for _, c, _ in res) / len(res)))
        res2 = run([q for q, _, _ in test2])
        acc2 = 100 * sum(answer_of(t) == a for (t, _, _), (_, a, _) in zip(res2, test2)) / len(res2)
        calls2 = sum(c for _, c, _ in res2) / len(res2)
        res_add = run([q for q, _, _ in test_add])
        add = (100 * sum(answer_of(t) == a for (t, _, _), (_, a, _) in zip(res_add, test_add)) / len(res_add),
               100 * sum(c > 0 for _, c, _ in res_add) / len(res_add))
        return acc, rate, acc2, calls2, res2, add

    model = lm.load(lm.INSTRUCT, train=True)
    model.eval()
    R.live(R.progress("measuring the model without tools", 0.05))
    acc0, _, acc0_2, _, _, add0 = score(model, use_tools=False)
    print("no tools: " + ", ".join(f"{d} digits {a:.0f}%" for d, a in acc0) + f"; two-step {acc0_2:.0f}%")

    print("SFT on the traces, tool output masked")
    R.live(R.progress("fine-tuning on tool traces", 0.3))
    model.train()
    sft_train(model, tok, data, epochs=1.0, lr=1e-5)  # (prompt, completion, mask) triples
    model.eval()
    R.live(R.progress("measuring the model with tools", 0.7))
    acc1, rate1, acc1_2, calls1_2, res2, add1 = score(model, use_tools=True)
    accn, _, accn_2, _, _, _ = score(model, use_tools=True, execute=False)
    print("with tools: " + ", ".join(f"{d} digits {a:.0f}% (calls {r:.0f}%)" for (d, a), (_, r) in zip(acc1, rate1))
          + f"; two-step {acc1_2:.0f}% with {calls1_2:.1f} calls; 2-digit additions {add1[0]:.0f}% right, "
          f"called on {add1[1]:.0f}%; tools off: " + ", ".join(f"{d} digits {a:.0f}%" for d, a in accn))

    # Replays: a two-step problem, and the training example's loss mask.
    ex = next((i for i, (t, c, _) in enumerate(res2) if c == 2 and answer_of(t) == test2[i][1]), 0)
    frames, caps = replay_frames(test2[ex][0], res2[ex][2])
    q5, a5, t5 = problem(random.Random(5), 4, True)
    p5, c5, m5 = encode_trace(tok, q5, t5)
    toks = lm.decode_tokens(tok, c5)
    colors = [R._mix(R.BLUE, .45) if k else R._mix(R.ORANGE, .6) for k in m5]
    mask_view = R.tokens(toks, colors=colors, tips=["trained (the model wrote this)" if k else "masked (the tool wrote this)" for k in m5],
                         label=f"A training trace: {sum(m5)} tokens trained, {len(m5) - sum(m5)} masked")
    del model
    lm.guard()

    parts = [
        title,
        R.intro(
            "<b>What this is.</b> Some things a language model is bad at, a few lines of code are perfect at. "
            "<b>Tool use</b> lets the model write a call, have the system run it, and read the result back. Here the "
            "tool is a calculator, the model is Qwen2.5-0.5B-Instruct, and the protocol is two tags: the model writes "
            "<code>&lt;calc&gt;4837*2916&lt;/calc&gt;</code>, generation <b>pauses</b>, the harness pastes "
            "<code>&lt;result&gt;14104692&lt;/result&gt;</code>, and the model continues. It learns the protocol "
            f"from {len(data):,} synthetic examples (SFT, chapter 4): easy sums answered in its head, harder ones "
            "with one call, and two-step problems needing two calls."),
        R.h3("1. A call, a pause, a result"),
        R.slider(frames, caps, "Generation as it happened (two-step problem)", interval_ms=1400),
        R.explain("blue = text the model generated; orange = text the tool inserted while generation was paused.",
                  "the second call uses the first call's result, which the model only knows because it read it "
                  "back: multi-step tool use is just this loop, run until the model stops calling."),
        mask_view,
        R.explain("the same picture at training time. The orange tokens are in the training text but out of the "
                  "loss.",
                  "if the result tokens were trained, the model would learn to <i>guess</i> the calculator's "
                  "output, exactly the thing it cannot do, instead of learning to ask."),
        R.h3("2. What the tool buys"),
        R.row(
            R.line_chart({"no tool (start model)": acc0, "trained, tool never runs": accn, "trained, with the tool": acc1},
                         "Multiplication accuracy by size", "digits per number", "% right", width=560, markers=True,
                         ylim=(0, 100)),
            R.bars([("2-digit additions (in its head in training)", add1[1])] +
                   [(f"{d}-digit multiplications", r) for d, r in rate1],
                   "When does it call? (% of problems where it called the tool)", unit="%", fmt="{:.0f}",
                   width=560, colors=[R.AQUA] + [R.BLUE] * len(rate1))),
        R.table(["two-step problems (3 digits)", "accuracy", "calls per problem"],
                [["start model, no tool", f"{acc0_2:.0f}%", "-"], ["trained, tools off", f"{accn_2:.0f}%", "-"],
                 ["trained, with the tool", f"{acc1_2:.0f}%", f"{calls1_2:.1f}"]]),
        R.explain(
            f"{args.test_per_level} held-out multiplications per size (a × b, both numbers that many digits), greedy "
            "decoding. 'Tool never runs' is the trained model with the same prompt, but generation is never paused: "
            "whatever it writes after <code>&lt;/calc&gt;</code> is its own guess at the result. Right: how often "
            f"it reaches for the tool. On 2-digit additions it answers {add1[0]:.0f}% right.",
            tool_story(acc0, accn, acc1, add1, rate1)),
        R.takeaways([
            "Tool use is generation with pauses: the model writes a call, the system executes it and pastes the "
            "result, generation resumes.",
            "Tool output is masked out of the loss: the model learns to ask, not to imitate the answer.",
            "When to call is learned from the data, like any other behaviour.",
            "MCP (the chapter's section 13.4) standardises the 'system' side: which tools exist and how to call "
            "them. The model-side mechanics are exactly this loop.",
        ]),
    ]
    return parts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
