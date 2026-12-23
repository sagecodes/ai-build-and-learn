"""Chapter 3: reasoning LLMs, as a trade of tokens for accuracy.

The paradigm shift the chapter describes: instead of only training a bigger model, spend more
compute at answer time. Two families, both measured here on the same hard maths problems
(AIME 2024 + 2025, integer answers so grading is exact):

  search against a verifier      sample many answers, then pick: majority vote (self-
                                 consistency), or best-of-N scored by a verifier (the model
                                 grading each candidate), or weighted vote
  modify the proposal            a model trained to reason first: Qwen4's reasoning_effort dial
  distribution                   (off / low / high) changes what it writes before answering

Every method lands on one chart: accuracy against completion tokens spent per problem.

    python -m ch03_reasoning.test_time --problems 12 --samples 8
    flyte run pipeline.py ch03_reasoning
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import statistics
from collections import Counter
from fractions import Fraction

import report as R


_TEX = [(r"\\(left|right|displaystyle|,|;|!)", ""), (r"\^\{?\\circ\}?", "°"),
        (r"\\cdot", "·"), (r"\\times", "×"), (r"\\le(q)?(?![a-z])", "≤"), (r"\\ge(q)?(?![a-z])", "≥"),
        (r"\\neq?(?![a-z])", "≠"),
        (r"\\pi", "π"), (r"\\infty", "∞"), (r"\\angle", "∠"), (r"\\triangle", "△"), (r"\\circ", "°"),
        (r"\\(text|mathrm|textbf|mathbf|operatorname)\{([^{}]*)\}", r"\2")]
_SUP = str.maketrans("0123456789+-n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ")


def readable_math(s: str) -> str:
    """AIME problems are LaTeX. The report has no math renderer, so turn the common bits into
    plain Unicode (\\sqrt{41} -> √41, \\frac{a}{b} -> (a)/(b), x^2 -> x²) and drop the $ signs.
    Anything it doesn't know stays as written: readable beats exact here."""
    for _ in range(3):  # nested fracs and roots, innermost first
        s = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", lambda m: f"({m[1]})/({m[2]})", s)
        s = re.sub(r"\\sqrt\{([^{}]*)\}", lambda m: "√" + (m[1] if re.fullmatch(r"\w+", m[1]) else f"({m[1]})"), s)
        s = re.sub(r"\\sqrt\s*(\w)", r"√\1", s)
    for pat, rep in _TEX:
        s = re.sub(pat, rep, s)
    s = re.sub(r"\^\{?([0-9n+-]+)\}?", lambda m: m[1].translate(_SUP), s)
    s = re.sub(r"\(([A-Za-z0-9√]+)\)/", r"\1/", s)   # (m)/(n) -> m/n when a side is one token
    s = re.sub(r"/\(([A-Za-z0-9√]+)\)", r"/\1", s)
    return s.replace("$", "").replace("\\{", "{").replace("\\}", "}")
from brain import Brain
from tinyagent import gather_limited

ASK = ("Solve the problem. Put the final answer in \\boxed{} at the end, as a plain number or "
       "fraction (no units).\n\nProblem: {problem}")
VERIFY = ("Here is a maths problem and a proposed solution. Check it carefully. Is the final answer "
          "correct? Reply with only a number from 0 to 100: your confidence that it is correct.\n\n"
          "Problem: {problem}\n\nProposed solution:\n{solution}")


# ── answers ─────────────────────────────────────────────────────────────────────

def boxed(text: str) -> str | None:
    """The contents of the last \\boxed{...}, braces matched."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    k = j
    while k < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        k += 1
    return text[j:k - 1] if depth == 0 else None


def number(s: str | None) -> Fraction | None:
    """A numeric value from a LaTeX-ish answer, or None if it isn't a plain number."""
    if s is None:
        return None
    s = s.strip().strip("$").replace("\\!", "").replace("\\,", "").replace(" ", "")
    s = re.sub(r"\\(left|right)", "", s).replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{[^}]*\}", "", s).replace("^\\circ", "").replace("^{\\circ}", "").replace("\\%", "")
    s = s.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s) else s
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s) or re.fullmatch(r"(-?)\\frac(\d)(\d)", s)
    try:
        if m:
            v = Fraction(int(m.group(2)), int(m.group(3)))
            return -v if m.group(1) else v
        if re.fullmatch(r"-?\d+/\d+", s):
            a, b = s.split("/")
            return Fraction(int(a), int(b))
        if re.fullmatch(r"-?\d+(\.\d+)?", s):
            return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None
    return None


AIME = [("HuggingFaceH4/aime_2024", "data/train-00000-of-00001.parquet", "AIME 2024"),
        ("MathArena/aime_2025", "data/train-00000-of-00001.parquet", "AIME 2025")]


def load_problems(n: int, which: str = "aime", seed: int = 0) -> list[dict]:
    """AIME 2024 + 2025 (60 competition problems, integer answers 0-999) by default: hard
    enough that test-time compute visibly matters. MATH-500 level 5 is the easier option
    (Qwen4 solved every sampled one with reasoning off in a smoke run)."""
    from huggingface_hub import hf_hub_download
    if which == "aime":
        import pyarrow.parquet as pq
        rows = []
        for repo, f, name in AIME:
            for r in pq.read_table(hf_hub_download(repo, f, repo_type="dataset")).to_pylist():
                rows.append({"problem": r["problem"], "answer": str(r["answer"]), "source": name})
    else:
        path = hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset")
        rows = [dict(json.loads(line), source="MATH-500 L5") for line in open(path)]
        rows = [r for r in rows if r["level"] == 5]
    pool = [r for r in rows if number(r["answer"]) is not None]
    random.Random(seed).shuffle(pool)
    return pool[:n]


# ── methods ─────────────────────────────────────────────────────────────────────

async def sample(brain: Brain, prob: dict, effort: str, n: int, max_tokens: int) -> list[dict]:
    replies = await brain.chat([{"role": "user", "content": ASK.replace("{problem}", prob["problem"])}],
                               effort=effort, n=n, max_tokens=max_tokens)
    replies = replies if isinstance(replies, list) else [replies]
    gold = number(prob["answer"])
    out = []
    for r in replies:
        ans = number(boxed(r.content))
        out.append({"answer": None if ans is None else str(ans), "correct": ans is not None and ans == gold,
                    "tokens": r.completion_tokens, "reasoning_chars": len(r.reasoning),
                    "text": r.content[-1500:], "truncated": r.finish_reason == "length"})
    return out


async def verify(brain: Brain, prob: dict, cand: dict) -> float:
    r = await brain.chat([{"role": "user", "content": VERIFY.replace("{problem}", prob["problem"])
                           .replace("{solution}", cand["text"])}], effort="off", max_tokens=8, temperature=0.0)
    m = re.search(r"\d+", r.content)
    cand["verify_tokens"] = r.completion_tokens + r.prompt_tokens  # the verifier reads the whole solution
    return min(100.0, float(m.group())) if m else 0.0


def vote(cands: list[dict], weights: list[float] | None = None) -> str | None:
    tally: Counter = Counter()
    for i, c in enumerate(cands):
        if c["answer"] is not None:
            tally[c["answer"]] += weights[i] if weights else 1
    return tally.most_common(1)[0][0] if tally else None


async def main(argv: list[str] | None = None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=int, default=60)
    ap.add_argument("--set", default="aime", choices=["aime", "math500"])
    ap.add_argument("--samples", type=int, default=8, help="N for majority vote / best-of-N")
    ap.add_argument("--efforts", default="off,low,high")
    a = ap.parse_args(argv or [])
    brain = Brain(concurrency=24)
    probs = load_problems(a.problems, a.set)
    source = " + ".join(sorted({p['source'] for p in probs}))
    efforts = a.efforts.split(",")
    head = [R.intro(
        "A reasoning model buys accuracy with tokens spent at answer time instead of at training time. "
        f"Here Qwen4 takes on {len(probs)} competition problems ({source}; integer answers, so grading is exact) "
        "under every test-time-compute strategy the chapter describes, and each lands on one chart: "
        "<b>accuracy against tokens spent</b>.")]
    R.live(*head, R.progress("sampling", 0.02))

    # 1. modify the proposal distribution: the effort dial, one answer each
    ladder: dict[str, list[dict]] = {}
    max_tok = {"off": 8192, "low": 16000, "high": 32000, "xhigh": 32000}
    for e in efforts:
        res = await gather_limited([sample(brain, p, e, 1, max_tok[e]) for p in probs], limit=24)
        ladder[e] = [r[0] for r in res]
        R.live(*head, R.progress(f"reasoning_effort={e} done", 0.1 + 0.25 * (efforts.index(e) + 1) / len(efforts)))

    # 2. search: N samples with reasoning off, then vote / verify
    pools = await gather_limited([sample(brain, p, "off", a.samples, 8192) for p in probs], limit=8)
    R.live(*head, R.progress("verifier scoring every candidate", 0.65))
    scores = await gather_limited([verify(brain, p, c) for p, pool in zip(probs, pools) for c in pool], limit=32)
    it = iter(scores)
    for pool in pools:
        for c in pool:
            c["score"] = next(it)

    golds = [str(number(p["answer"])) for p in probs]
    ks = [k for k in (1, 2, 4, 8, 16, 32, 64) if k <= a.samples]
    curves: dict[str, list[tuple[float, float]]] = {"majority vote": [], "best-of-N (verifier)": [],
                                                    "weighted vote": [], "pass@N (oracle)": []}
    acc_at: dict[str, dict[int, float]] = {k: {} for k in curves}
    gen_tok = statistics.mean(c["tokens"] for pool in pools for c in pool)
    ver_tok = statistics.mean(c.get("verify_tokens", 0) for pool in pools for c in pool)
    for k in ks:
        maj = statistics.mean(vote(pool[:k]) == g for pool, g in zip(pools, golds))
        bon = statistics.mean(max(pool[:k], key=lambda c: c["score"])["answer"] == g for pool, g in zip(pools, golds))
        wv = statistics.mean(vote(pool[:k], [c["score"] for c in pool[:k]]) == g for pool, g in zip(pools, golds))
        orc = statistics.mean(any(c["correct"] for c in pool[:k]) for pool in pools)
        for name, acc, cost in (("majority vote", maj, k * gen_tok), ("best-of-N (verifier)", bon, k * (gen_tok + ver_tok)),
                                ("weighted vote", wv, k * (gen_tok + ver_tok)), ("pass@N (oracle)", orc, k * gen_tok)):
            curves[name].append((cost, acc))
            acc_at[name][k] = acc
    ladder_pts = {e: (statistics.mean(c["tokens"] for c in ladder[e]), statistics.mean(c["correct"] for c in ladder[e]))
                  for e in efforts}
    for e, (tok, acc) in ladder_pts.items():
        curves[f"effort={e}"] = [(tok, acc)]

    parts = list(head)
    n = len(probs)
    parts.append(R.h3("Accuracy against tokens spent"))
    cols = {"majority vote": R.BLUE, "best-of-N (verifier)": R.ORANGE, "weighted vote": R.MAGENTA,
            "pass@N (oracle)": R.MUTED, **{f"effort={e}": c for e, c in zip(efforts, (R.AQUA, R.YELLOW, R.GREEN, R.VIOLET))}}
    parts.append(R.line_chart(curves, f"{n} problems ({source}) · tokens per problem (log scale)",
                              "completion tokens per problem (incl. verifier reads)", "accuracy",
                              colors=cols, logx=True, markers=True, ylim=(0, 1), width=760, height=380))
    parts.append(R.explain(
        how=f"Each line is one way of spending compute. The search methods sample N = 1, 2, 4 … {a.samples} answers "
            "with reasoning off and then pick one: the most common (majority vote), the one the verifier trusts "
            "most (best-of-N), or votes weighted by the verifier's confidence. Pass@N (grey) is the ceiling: "
            "the share of problems where at least one of the N samples was right, i.e. a perfect verifier. The "
            "single dots are one answer each at a higher reasoning_effort. Hover to read any point."))

    se = R.se_prop(0.5, n)
    best_e = max(efforts, key=lambda e: ladder_pts[e][1])
    kmax = ks[-1]
    pts = [
        f"One answer with reasoning off scored {R.pct(ladder_pts['off'][1])} using {ladder_pts['off'][0]:,.0f} tokens; "
        f"the best effort setting ({best_e}) scored {R.pct(ladder_pts[best_e][1])} with {ladder_pts[best_e][0]:,.0f}. "
        f"Versus reasoning off that is {R.gap_words(ladder_pts[best_e][1], ladder_pts['off'][1], se * 1.41)}."
        if "off" in ladder_pts else "",
        f"Majority vote over {kmax} samples: {R.pct(acc_at['majority vote'][kmax])} (from {R.pct(acc_at['majority vote'][1])} "
        f"at N = 1). Best-of-{kmax} with the verifier: {R.pct(acc_at['best-of-N (verifier)'][kmax])}. Weighted vote: "
        f"{R.pct(acc_at['weighted vote'][kmax])}.",
        f"The oracle ceiling at N = {kmax} is {R.pct(acc_at['pass@N (oracle)'][kmax])}: the right answer was somewhere in "
        f"the pool that often, and a picker can only lose from there. The gap between the ceiling and the best "
        f"picker ({R.pct(acc_at['pass@N (oracle)'][kmax] - max(acc_at[m][kmax] for m in ('majority vote', 'best-of-N (verifier)', 'weighted vote')))}) "
        "is what a better verifier could still win.",
    ]
    cheapest = min(((m, cost) for m, c in curves.items() if not m.startswith("pass") for cost, acc in c
                    if acc >= ladder_pts[best_e][1] - 1e-9), key=lambda x: x[1], default=None)
    if cheapest:
        pts.append(f"The cheapest way on this chart to reach {R.pct(ladder_pts[best_e][1])}: {cheapest[0]} at "
                   f"{cheapest[1]:,.0f} tokens per problem.")
    parts.append(R.explain(notice=" ".join(p for p in pts if p)))

    # how long it thinks, right vs wrong
    if "high" in ladder or "low" in ladder:
        e = "high" if "high" in ladder else "low"
        right = [c["tokens"] for c in ladder[e] if c["correct"]]
        wrong = [c["tokens"] for c in ladder[e] if not c["correct"]]
        trunc = sum(c["truncated"] for c in ladder[e])
        parts.append(R.h3(f"How long it thinks: reasoning_effort={e}"))
        items = sorted(((f"{'✓' if c['correct'] else '✗'} problem {i + 1}", c["tokens"]) for i, c in enumerate(ladder[e])),
                       key=lambda x: -x[1])
        parts.append(R.bars(items, "completion tokens per problem (✓ right, ✗ wrong)", fmt="{:,.0f}",
                            colors=[R.GREEN if lab.startswith("✓") else R.RED for lab, _ in items], width=640))
        if right and wrong:
            parts.append(R.explain(notice=f"Right answers used {statistics.median(right):,.0f} tokens (median), wrong ones "
                                          f"{statistics.median(wrong):,.0f}. {trunc} of {n} hit the token limit before "
                                          "answering. A reasoning model spends more on what it finds hard, and a long "
                                          "trace is often a sign it is stuck, not that it is being careful."))

    # one problem, every candidate
    parts.append(R.h3("Inside one search: every candidate for one problem"))
    split = [i for i, pool in enumerate(pools) if 0 < sum(c["correct"] for c in pool) < len(pool)]
    i = max(split, key=lambda i: len({c["answer"] for c in pools[i]})) if split else 0
    pool = pools[i]
    chips = "".join(
        f'<span class="pill" title="verifier {c["score"]:.0f}" style="background:{R._mix(R.GREEN if c["correct"] else R.RED, 0.25 + 0.6 * c["score"] / 100)}">'
        f'{R.esc(c["answer"] or "no answer")} · {c["score"]:.0f}</span>' for c in pool)
    tally = Counter(c["answer"] for c in pool)
    parts.append(R.intro(f"<b>Problem:</b> {R.esc(readable_math(probs[i]['problem'])[:600])}<br><b>Correct answer:</b> {R.esc(golds[i])}"
                         f"<br><br>{chips}<br><span style='color:{R.MUTED};font-size:12px'>each chip: one sample's answer "
                         f"· the verifier's confidence; green = right, opacity = confidence. Votes: "
                         f"{R.esc(', '.join(f'{k}: {v}' for k, v in tally.most_common()))}</span>"))
    parts.append(R.explain(notice=f"Majority vote picked {R.esc(str(vote(pool)))}; the verifier's favourite was "
                                  f"{R.esc(str(max(pool, key=lambda c: c['score'])['answer']))}; the right answer is "
                                  f"{R.esc(golds[i])}."))

    rows = [[e, R.pct(ladder_pts[e][1]), f"{ladder_pts[e][0]:,.0f}"] for e in efforts]
    rows += [[f"{m}, N = {k}", R.pct(acc_at[m][k]), f"{curves[m][ks.index(k)][0]:,.0f}"]
             for m in ("majority vote", "best-of-N (verifier)", "weighted vote", "pass@N (oracle)") for k in (ks[0], ks[-1])]
    parts.append(R.table(["method", "accuracy", "tokens per problem"], rows,
                         caption=f"{n} problems; a rate on {n} problems wobbles by about ±{100 * se:.0f} pts (1 standard error)"))
    pickers = ("majority vote", "best-of-N (verifier)", "weighted vote")
    gains = {m: acc_at[m][ks[-1]] - acc_at[m][ks[0]] for m in pickers}
    up = [m for m in pickers if gains[m] > 0]
    down = [m for m in pickers if gains[m] <= 0]
    dial = (f"Test-time compute is a dial, but not every knob turns it: from N = {ks[0]} to {ks[-1]}, "
            + (", ".join(f"{m} {R.pct(acc_at[m][ks[0]])} → {R.pct(acc_at[m][ks[-1]])}" for m in pickers)) + ". "
            + (f"More samples did not help {' or '.join(down)}: a picker that cannot tell right from wrong "
               "spends the extra tokens for nothing." if down else "Every picker turned more samples into more accuracy."))
    best_m = max(pickers, key=lambda m: acc_at[m][ks[-1]])
    best_e = max(efforts, key=lambda e: ladder_pts[e][1])
    tok_m, acc_m = curves[best_m][-1][0], acc_at[best_m][ks[-1]]
    tok_e, acc_e = ladder_pts[best_e]
    move = (f"Changing the proposal distribution beat searching over it: one answer at effort={best_e} scored "
            f"{R.pct(acc_e)} on {tok_e:,.0f} tokens, vs {R.pct(acc_m)} for the best search ({best_m}, N = {ks[-1]}) "
            f"on {tok_m:,.0f}. A reasoning model spends its tokens on one deliberate answer instead of many quick ones."
            if acc_e >= acc_m and tok_e <= tok_m else
            f"Here searching over quick answers held its own: {best_m} at N = {ks[-1]} scored {R.pct(acc_m)} on "
            f"{tok_m:,.0f} tokens vs {R.pct(acc_e)} for one answer at effort={best_e} on {tok_e:,.0f}.")
    parts.append(R.takeaways([
        dial,
        "Search needs a way to pick: majority vote needs nothing extra, a verifier costs a read of every candidate, "
        "and the oracle line shows how much is left on the table by an imperfect picker.",
        move,
        f"Measured, not assumed: with {n} problems, differences under about {200 * se:.0f} points are noise.",
    ]))
    parts.append(R.details("Brain usage", R.text(json.dumps(brain.usage(), indent=1))))
    return parts


if __name__ == "__main__":
    import pathlib
    import sys
    out = asyncio.run(main(sys.argv[1:]))
    pathlib.Path("ch03_smoke.html").write_text(R.STYLE + "".join(out))
    print("wrote ch03_smoke.html")
