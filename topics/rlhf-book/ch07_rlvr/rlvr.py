"""Chapter 7: reinforcement learning with verifiable rewards (RLVR).

No reward model this time. The reward is a checker: 1 if the final number matches the
answer key, 0 if not. GRPO on grade-school maths (GSM8K) with Qwen2.5-0.5B-Instruct:
8 attempts per problem, each attempt's advantage = (its score - the group's mean) / std.

The report looks at four things the chapter discusses:
  - the group: when all 8 attempts are right (or all wrong) the advantage is 0 for every
    one, and the problem teaches nothing. How much of each batch is wasted like that?
  - accuracy on held-out problems as training goes on
  - pass@k before and after: does RL teach new solutions, or make the model pick the ones
    it could already find? (pass@k = chance at least one of k attempts is right)
  - entropy and length: what happens to the model's randomness and its reasoning length

    python -m ch07_rlvr.rlvr                   # about 60 minutes
    python -m ch07_rlvr.rlvr --steps 40
"""

from __future__ import annotations

import argparse
import logging
import math
import random
import re

import lm
import report as R
import rl

log = logging.getLogger(__name__)

SYSTEM = ("Solve the problem step by step, briefly. Then give the final answer on its own last line "
          "in the form 'Answer: <number>'.")
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def load_gsm8k(split: str):
    from datasets import load_dataset
    rows = load_dataset("openai/gsm8k", "main", split=split)
    return [(r["question"], r["answer"].split("####")[-1].strip().replace(",", "")) for r in rows]


def extract(text: str) -> str | None:
    """The model's final answer: the number after the last 'Answer:', else the last number."""
    tail = text.rsplit("Answer:", 1)[-1] if "Answer:" in text else text
    nums = _NUM.findall(tail)
    if not nums:
        return None
    return nums[-1 if "Answer:" not in text else 0].replace(",", "").rstrip(".")


def correct(text: str, key: str) -> bool:
    got = extract(text)
    if got is None:
        return False
    try:
        return abs(float(got) - float(key)) < 1e-6
    except ValueError:
        return False


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator (Chen et al. 2021): chance that k of the n samples include a right one."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def accuracy(policy, tok, problems, n: int = 1, temperature: float = 0.0, max_new: int = 320):
    texts = [lm.chat(tok, q, SYSTEM) for q, _ in problems]
    out = lm.sample(policy, tok, texts, n=n, max_new_tokens=max_new, temperature=temperature, batch_size=128)
    counts = [sum(correct(s.text, key) for s in g) for g, (_, key) in zip(out, problems)]
    return counts, out


def group_card(prompt: str, key: str, samples, rewards) -> str:
    """Eight attempts at one problem with their score and GRPO advantage."""
    import torch
    r = torch.tensor(rewards, dtype=torch.float32)
    adv = ((r - r.mean()) / (r.std() + 1e-4)).tolist()
    cards = []
    for s, x, a in zip(samples, rewards, adv):
        ok = x > 0.5
        mark = f'<span style="color:{R.GOOD if ok else R.BAD}">{"✓ right" if ok else "✗ wrong"}</span>'
        cards.append(f'<div class="chat" style="width:300px;border-top:3px solid {R.shade(a, 2.0)}">'
                     f'<div class="m">{mark} · answer {R.esc(str(extract(s.text)))} · advantage <b>{a:+.2f}</b></div>'
                     f'<div class="a" style="font-size:12px;max-height:180px;overflow:auto">{R.esc(s.text)}</div></div>')
    head = f'<div class="u" style="margin:6px 0">👤 {R.esc(prompt)} <span class="pill">key: {R.esc(key)}</span></div>'
    return head + R.row(*cards)


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--temperature", type=float, default=0.7,
                    help="sampling temperature for rollouts and pass@k (1.0 is word salad at 0.5B)")
    ap.add_argument("--beta", type=float, default=0.0, help="KL penalty (0: the usual RLVR choice)")
    ap.add_argument("--test", type=int, default=300, help="held-out problems for accuracy")
    ap.add_argument("--passk", type=int, default=64, help="problems for the pass@k curve")
    ap.add_argument("--k", type=int, default=32, help="samples per problem for pass@k")
    args = ap.parse_args(argv)
    lm.guard()
    title = "<h2>Chapter 7: Reasoning with verifiable rewards (RLVR)</h2>"
    R.set_live_title(title)
    train_set = load_gsm8k("train")
    test_set = load_gsm8k("test")
    random.Random(0).shuffle(test_set)
    held, pk_set = test_set[:args.test], test_set[args.test:args.test + args.passk]
    key_of = {q: k for q, k in train_set}

    def reward_fn(prompts, samples):
        return [1.0 if correct(s.text, key_of[p]) else 0.0 for p, s in zip(prompts, samples)]

    tok = lm.tokenizer(lm.INSTRUCT)
    policy = lm.load(lm.INSTRUCT, train=True)

    # Before: held-out accuracy and pass@k of the starting model.
    print("Measuring the starting model")
    R.live(R.progress("measuring the starting model: accuracy and pass@k", 0.0))
    acc0, _ = accuracy(policy, tok, held)
    pk0, pk0_samples = accuracy(policy, tok, pk_set, n=args.k, temperature=args.temperature)
    acc_curve = [(0, 100 * sum(acc0) / len(held))]
    print(f"  start: greedy accuracy {acc_curve[0][1]:.1f}%")

    cfg = rl.Config(algo="grpo", steps=args.steps, prompts_per_step=args.prompts_per_step, group=args.group,
                    max_new_tokens=args.max_new, lr=args.lr, beta=args.beta, reward_scale=1.0,
                    temperature=args.temperature,
                    system=SYSTEM, snapshot_steps=(1, args.steps // 2, args.steps), eval_every=10 ** 9,
                    track_entropy=True)
    groups_seen = {}
    eval_every = max(1, args.steps // 10)

    def on_step(step, hist, pol):
        if step % eval_every == 0 or step == args.steps:
            c, _ = accuracy(pol, tok, held)
            acc_curve.append((step, 100 * sum(c) / len(held)))
            print(f"  step {step}: greedy accuracy {acc_curve[-1][1]:.1f}%")
        if step % 5 == 0 or step == args.steps:
            R.live(R.progress(f"GRPO step {step} of {args.steps}", step / args.steps), charts(hist, acc_curve))

    # Keep the groups the snapshots saw, for the group cards (rl.train only keeps one).
    orig_fn = reward_fn

    def recording_fn(prompts, samples):
        r = orig_fn(prompts, samples)
        groups_seen.setdefault("last", (prompts, samples, r))
        if "first" not in groups_seen:
            groups_seen["first"] = (prompts, samples, r)
        groups_seen["last"] = (prompts, samples, r)
        return r

    print(f"GRPO: {args.steps} steps x {args.prompts_per_step} problems x {args.group} attempts")
    policy, hist = rl.train(cfg, [q for q, _ in train_set], recording_fn, on_step=on_step, policy=policy, tok=tok)

    print("Measuring the trained model")
    R.live(R.progress("measuring the trained model: pass@k", 0.98), charts(hist, acc_curve))
    pk1, pk1_samples = accuracy(policy, tok, pk_set, n=args.k, temperature=args.temperature)
    ks = [k for k in (1, 2, 4, 8, 16, 32, 64, 128) if k <= args.k]
    curve0 = [(k, 100 * sum(pass_at_k(args.k, c, k) for c in pk0) / len(pk0)) for k in ks]
    curve1 = [(k, 100 * sum(pass_at_k(args.k, c, k) for c in pk1) / len(pk1)) for k in ks]
    solved0 = sum(c > 0 for c in pk0)
    solved1 = sum(c > 0 for c in pk1)
    gained = sum(a == 0 and b > 0 for a, b in zip(pk0, pk1))
    lost = sum(a > 0 and b == 0 for a, b in zip(pk0, pk1))
    print(f"  pass@1 {curve0[0][1]:.1f}% -> {curve1[0][1]:.1f}%, pass@{ks[-1]} {curve0[-1][1]:.1f}% -> "
          f"{curve1[-1][1]:.1f}%; problems solved at least once: {solved0} -> {solved1} "
          f"(+{gained} new, -{lost} lost)")

    # Per-problem shift: how many of the k attempts were right, before vs after.
    shift = sorted(zip(pk0, pk1), key=lambda t: (t[0], t[1]))
    first_prompts, first_samples, first_r = groups_seen["first"]
    g = args.group
    first_groups = [(first_prompts[i * g], first_samples[i * g:(i + 1) * g], first_r[i * g:(i + 1) * g])
                    for i in range(len(first_prompts) // g)]
    mixed = [x for x in first_groups if 0 < sum(x[2]) < g]
    flat = [x for x in first_groups if sum(x[2]) in (0, g)]
    show = (mixed[:2] + flat[:1]) or first_groups[:3]
    cards = [group_card(p, key_of[p], s, r) for p, s, r in show]
    caps = [f"{int(sum(r))} of {g} right" + (": every advantage is 0, nothing to learn" if sum(r) in (0, g) else "")
            for _, _, r in show]

    # Same problem, start vs end (a held-out one that changed the most).
    diff = max(range(len(pk_set)), key=lambda i: pk1[i] - pk0[i])
    before_after = R.row(
        R.chat_card(pk_set[diff][0], pk0_samples[diff][0].text, width=480,
                    title=f"before: {pk0[diff]} of {args.k} attempts right",
                    meta=f"{'✓' if correct(pk0_samples[diff][0].text, pk_set[diff][1]) else '✗'} key {pk_set[diff][1]}"),
        R.chat_card(pk_set[diff][0], pk1_samples[diff][0].text, width=480,
                    title=f"after: {pk1[diff]} of {args.k} attempts right",
                    meta=f"{'✓' if correct(pk1_samples[diff][0].text, pk_set[diff][1]) else '✗'} key {pk_set[diff][1]}"))

    rows = hist.rows
    zero = rl.smooth([(r["step"], 100 * r["zero_adv_groups"]) for r in rows], 5)
    parts = [
        title,
        R.intro(
            "<b>What this is.</b> Chapter 6 trained against a reward <i>model</i>, a learned guess at what "
            "people like. For maths there is something better: <b>check the answer</b>. The reward is 1 if the "
            "final number matches the answer key and 0 otherwise. No reward model to fool, no human labels, "
            "and it scales to as many problems as you have answer keys. This is the recipe behind the "
            "reasoning models (o1, DeepSeek-R1) the chapter covers, here at toy scale: Qwen2.5-0.5B-Instruct, "
            f"grade-school maths (GSM8K), GRPO with {g} attempts per problem, {args.prompts_per_step} problems "
            f"per step, {args.steps} steps, KL penalty β = {args.beta:g}."),
        R.h3("1. Eight attempts, one advantage each"),
        R.slider(cards, caps, "Groups from the first training step", interval_ms=4000),
        R.explain(
            "the eight attempts at one training problem in the first step. The coloured bar on top of each card "
            "is its GRPO advantage (blue = pushed up, red = pushed down).",
            "right answers get a positive advantage and wrong ones negative, scaled by the group's spread. When "
            "all eight agree, right or wrong, the spread is zero and so is every advantage: that problem "
            "contributes nothing to the update. RLVR learns only from problems the model can <i>sometimes</i> "
            "solve."),
        charts(hist, acc_curve),
        R.explain(
            "top left: held-out accuracy, one greedy answer per problem on "
            f"{len(held)} test problems the model never trains on. Top right: share of training groups where "
            "all attempts agreed (no signal). Bottom: answer length and the model's average next-token "
            "entropy (its randomness, in nats).",
            training_story(acc_curve, rows, args.beta)),
        R.h3("2. Does RL teach new solutions, or sharpen old ones?"),
        R.line_chart({"before RL": curve0, "after RL": curve1}, "pass@k on held-out problems", "k (attempts per problem)",
                     "% of problems solved by at least one of k", width=620, logx=True, markers=True, ylim=(0, 100)),
        R.explain(
            f"{len(pk_set)} held-out problems, {args.k} sampled attempts each (temperature {args.temperature:g}), before and after "
            "training. pass@k = the chance at least one of k attempts is right (the unbiased estimator).",
            passk_story(curve0, curve1, ks, solved0, solved1, gained, lost)),
        shift_chart(shift, args.k),
        before_after,
        R.takeaways([
            "A verifiable reward is a checker, not a model: nothing to over-optimise except the checker itself.",
            "GRPO's group gives each attempt a baseline from its siblings. All right or all wrong = zero "
            "advantage, so only problems at the edge of the model's ability teach it anything.",
            "At this scale RL mostly raises pass@1 by concentrating probability on solutions the model could "
            "already find; it does not reliably raise pass@k at large k, and can lower it.",
            "Left alone, entropy collapses: the policy stops exploring and the gains reverse. Recipes keep it "
            "alive with a KL penalty, entropy bonuses, higher clip ranges (DAPO's clip-higher) or temperature "
            "schedules.",
        ]),
    ]
    del policy
    lm.guard()
    return parts


def training_story(acc_curve, rows, beta: float = 0.0) -> str:
    """Section 1's 'what to notice', from the measured curves."""
    a0, a1 = acc_curve[0][1], acc_curve[-1][1]
    pk_step, pk = max(acc_curve, key=lambda t: t[1])
    out = []
    if pk - a1 > 5 and pk_step < acc_curve[-1][0]:
        out.append(f"Accuracy climbs from {a0:.0f}% to {pk:.0f}% by step {pk_step}, then gives most of it back "
                   f"({a1:.0f}% at the end).")
    else:
        out.append(f"Accuracy goes from {a0:.0f}% to {a1:.0f}%.")
    third = max(1, len(rows) // 10)
    e0 = sum(r["entropy"] for r in rows[:third]) / third if "entropy" in rows[0] else None
    e1 = sum(r["entropy"] for r in rows[-third:]) / third if e0 is not None else None
    if e0 and e1 < e0 / 3:
        out.append(f"The entropy chart says why: the model's randomness falls from {e0:.2f} to {e1:.2f} nats per "
                   f"token, {e0 / e1:.0f} times lower. This is <b>entropy collapse</b>. "
                   + ("With no KL penalty nothing holds the policy near where it started, so it commits" if beta == 0
                      else f"The KL penalty (β = {beta:g}) is too weak to hold it, so the policy commits") + " ever harder to the answers that "
                   "were rewarded early, stops exploring, and its eight attempts become eight copies of one "
                   "attempt. Copies that are wrong together teach nothing.")
    elif e0:
        out.append(f"Entropy goes from {e0:.2f} to {e1:.2f} nats per token as the policy commits.")
    z0 = sum(r["zero_adv_groups"] for r in rows[:third]) / third
    zm = min(sum(r["zero_adv_groups"] for r in rows[i:i + third]) / third for i in range(0, len(rows) - third + 1))
    z1 = sum(r["zero_adv_groups"] for r in rows[-third:]) / third
    why = " (mostly all-wrong: the model rarely solves them)" if rows[0]["reward"] < 0.3 else ""
    out.append(f"Groups with no signal start at {z0:.0%}{why}, fall to "
               f"{zm:.0%} as it learns, and end at {z1:.0%}.")
    if z1 > zm + 0.05:
        out.append(" The late rise is the collapse again: identical attempts agree, right or wrong.")
    return " ".join(out).replace(".  ", ". ")


def passk_story(curve0, curve1, ks, solved0, solved1, gained, lost) -> str:
    out = [f"pass@1 goes from {curve0[0][1]:.0f}% to {curve1[0][1]:.0f}%; at k = {ks[-1]} it is "
           f"{curve0[-1][1]:.0f}% before and {curve1[-1][1]:.0f}% after. Problems solved at least once: {solved0} "
           f"before, {solved1} after ({gained} newly solved, {lost} lost)."]
    if curve1[-1][1] < curve0[-1][1] - 3:
        out.append("RL made the model better at its first try and <i>worse</i> at finding a solution with many "
                   "tries: it narrowed what the model will say, and some correct solutions it used to find "
                   "sometimes are gone. This is the effect the chapter discusses (RL sharpening rather than "
                   "expanding), probably made worse here by the entropy collapse above.")
    elif abs(curve1[-1][1] - curve0[-1][1]) <= 3:
        out.append("The curves meet at large k: most of the gain is the model choosing, more often, a solution it "
                   "could already find. RL sharpened the distribution more than it expanded it.")
    else:
        out.append("The gain holds at large k too: RL found solutions the model rarely produced before.")
    return " ".join(out)


def shift_story(shift, k) -> str:
    up = sum(b > a for a, b in shift)
    down = sum(b < a for a, b in shift)
    zero0 = [b for a, b in shift if a == 0]
    lost = sum(1 for a, b in shift if a > 0 and b == 0)
    out = [f"{up} problems moved up, {down} down."]
    if zero0:
        stay = sum(b == 0 for b in zero0)
        out.append(f"Of the {len(zero0)} problems at 0/{k} before, {stay} are still at 0: RL rarely finds a "
                   "solution the model never produced.")
    if lost:
        out.append(f"{lost} problems went the other way, from solved sometimes to never.")
    mid_up = sum(1 for a, b in shift if 0 < a < k and b > a)
    out.append(f"Most of the upward movement ({mid_up} of {up}) is problems the model already solved sometimes.")
    return " ".join(out)


def charts(hist, acc_curve) -> str:
    rows = hist.rows
    zero = rl.smooth([(r["step"], 100 * r["zero_adv_groups"]) for r in rows], 5)
    out = R.row(
        R.line_chart({"held-out accuracy": acc_curve}, "Held-out accuracy (greedy)", "GRPO step", "% right",
                     width=520, markers=True),
        R.line_chart({"groups with no signal": zero, "training reward": rl.smooth(
            [(r["step"], 100 * r["reward"]) for r in rows], 5)}, "Training batches", "GRPO step", "%", width=560,
            ylim=(0, 100)))
    if rows and "entropy" in rows[0]:
        out += R.row(
            R.line_chart({"tokens per answer": rl.smooth([(r["step"], r["len"]) for r in rows], 5)},
                         "Answer length", "GRPO step", "tokens", width=520),
            R.line_chart({"entropy": rl.smooth([(r["step"], r["entropy"]) for r in rows], 5)},
                         "Next-token entropy", "GRPO step", "nats per token", width=520))
    return out


def shift_chart(shift, k) -> str:
    """Every held-out problem as a dot: right attempts out of k, before (x) vs after (y)."""
    W, H, L, B = 420, 360, 48, 40
    g = [f'<rect width="{W}" height="{H}" rx="6" fill="{R.SURFACE}"/>']
    sx = lambda v: L + v / k * (W - L - 16)  # noqa: E731
    sy = lambda v: H - B - v / k * (H - B - 16)  # noqa: E731
    g.append(f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(k)}" y2="{sy(k)}" stroke="{R.INK2}" stroke-dasharray="4 4"/>')
    counts = {}
    for a, b in shift:
        counts[(a, b)] = counts.get((a, b), 0) + 1
    for (a, b), n in counts.items():
        col = R.BLUE if b > a else (R.RED if b < a else R.MUTED)
        g.append(f'<circle cx="{sx(a):.1f}" cy="{sy(b):.1f}" r="{3 + 2 * math.sqrt(n - 1):.1f}" fill="{col}" '
                 f'stroke="{R.SURFACE}" stroke-width="2" opacity="0.9"><title>{n} problem(s): {a}/{k} right before, '
                 f'{b}/{k} after</title></circle>')
    for v in (0, k // 4, k // 2, 3 * k // 4, k):
        g.append(f'<text x="{sx(v):.1f}" y="{H - B + 15}" fill="{R.MUTED}" font-size="11" text-anchor="middle">{v}</text>')
        g.append(f'<text x="{L - 8}" y="{sy(v) + 4:.1f}" fill="{R.MUTED}" font-size="11" text-anchor="end">{v}</text>')
    g.append(f'<text x="{(W + L) / 2}" y="{H - 8}" fill="{R.INK2}" font-size="12" text-anchor="middle">'
             f"right attempts before RL (of {k})</text>")
    g.append(f'<text x="14" y="{(H - B) / 2}" fill="{R.INK2}" font-size="12" text-anchor="middle" '
             f'transform="rotate(-90 14 {(H - B) / 2})">after RL (of {k})</text>')
    up = sum(b > a for a, b in shift)
    down = sum(b < a for a, b in shift)
    return R.row(
        f'<div><div style="font-weight:600;margin:6px 2px">Each held-out problem, before vs after</div>'
        f'<svg width="{W}" height="{H}" style="max-width:100%">{"".join(g)}</svg></div>',
        R.explain("one dot per problem (bigger = several problems on the same spot). Above the dashed line = "
                  "more of its attempts are right after RL. Hover a dot for the counts.",
                  shift_story(shift, k)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
