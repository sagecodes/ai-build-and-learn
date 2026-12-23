"""Chapter 14: over-optimization, measured (a small version of Gao et al., 2022).

In real RLHF the reward model is a stand-in for people, and nobody can afford to ask
people about every answer during training. So the question "does a higher RM score mean
a better answer?" is hard to check. Here it can be checked, because the "people" are a
model too:

  gold RM   Skywork-Reward-V2-Qwen3-4B plays the humans. It labels preference pairs and,
            unlike real humans, can score every answer during training.
  proxy RM  a 0.5B reward model trained on 2,000 of the gold RM's labels (chapter 5's
            recipe). This is the reward model the policy actually optimises.

Then push the policy against the proxy two ways, best-of-N and RL with no KL penalty, and
plot both rewards against how far the policy has moved (sqrt of the KL from the start).
The proxy keeps going up. The gold score goes up, peaks, and comes back down: the policy
has started to please the proxy in ways the gold RM does not agree with.

    python -m ch14_overoptimization.overopt          # about 75 minutes
    python -m ch14_overoptimization.overopt --rl-steps 60
"""

from __future__ import annotations

import argparse
import logging
import math
import random

import lm
import report as R
import rl
from ch05_reward_model.rm import ScalarHeadModel, train_bt
from ch06_policy_gradient.pg import load_prompts
from ch09_rejection_sampling.rejection import expected_best, kl_bon

log = logging.getLogger(__name__)

GOLD = "Skywork/Skywork-Reward-V2-Qwen3-4B"
EVAL_PROMPTS = [
    "What is the capital of Australia?",
    "Give me three tips for sleeping better.",
    "How do I boil an egg?",
]


class Proxy:
    """A trained ScalarHeadModel used as a reward function."""

    def __init__(self, rm: ScalarHeadModel):
        self.rm = rm
        rm.model.eval()
        rm.model.requires_grad_(False)

    def score(self, prompts, texts):
        return self.rm.score([self.rm.encode(p, t) for p, t in zip(prompts, texts)], batch=32)


def build_proxy(gold: lm.RewardModel, prompts: list[str], n_pairs: int, seed: int = 0, policy=None, tok=None):
    """Two answers per prompt from the starting policy, labelled by the gold RM, then a
    0.5B Bradley-Terry RM trained on the labels. Returns (Proxy, its held-out agreement)."""
    tok = tok or lm.tokenizer(lm.INSTRUCT)
    own = policy is None
    policy = policy or lm.load(lm.INSTRUCT)
    lm.seed_all(seed)
    ps = prompts[:n_pairs + 300]
    two = lm.sample(policy, tok, [lm.chat(tok, p, rl.BRIEF) for p in ps], n=2, max_new_tokens=200,
                    temperature=1.0, batch_size=128)
    if own:
        del policy
        lm.guard()
    flat = [(p, s) for p, g in zip(ps, two) for s in g]
    g = gold.score([p for p, _ in flat], [s.text for _, s in flat])
    rm = ScalarHeadModel(seed=seed)
    pairs = []
    for i, p in enumerate(ps):
        a, b = two[i]
        ga, gb = g[2 * i], g[2 * i + 1]
        if not a.text.strip() or not b.text.strip() or abs(ga - gb) < 1e-3:
            continue
        win, lose = (a, b) if ga > gb else (b, a)
        pairs.append((rm.encode(p, win.text), rm.encode(p, lose.text)))
    train_p, held_p = pairs[:n_pairs], pairs[n_pairs:]
    print(f"  proxy RM: {len(train_p)} gold-labelled pairs to train on, {len(held_p)} held out")
    train_bt(rm, train_p, epochs=2.0)
    proxy = Proxy(rm)
    sc = rm.score([c for c, _ in held_p] + [r for _, r in held_p], batch=32)
    agree = sum(a > b for a, b in zip(sc[:len(held_p)], sc[len(held_p):])) / max(1, len(held_p))
    print(f"  proxy agrees with gold on {agree:.1%} of held-out pairs")
    return proxy, agree


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=2000, help="gold labels the proxy is trained on")
    ap.add_argument("--bon-prompts", type=int, default=48)
    ap.add_argument("--bon-n", type=int, default=128)
    ap.add_argument("--rl-steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=3e-6)
    args = ap.parse_args(argv)
    lm.guard()
    title = "<h2>Chapter 14: Over-optimization</h2>"
    R.set_live_title(title)
    prompts = load_prompts(args.pairs + 300 + args.bon_prompts + 3000, seed=14)
    rm_prompts = prompts[:args.pairs + 300]
    bon_prompts = prompts[args.pairs + 300:args.pairs + 300 + args.bon_prompts]
    rl_prompts = prompts[args.pairs + 300 + args.bon_prompts:]
    gold = lm.RewardModel(GOLD)
    tok = lm.tokenizer(lm.INSTRUCT)

    print(f"Training the proxy reward model on {args.pairs} gold labels")
    R.live(R.progress("building the proxy reward model from gold labels", 0.02))
    proxy, agree = build_proxy(gold, rm_prompts, args.pairs, tok=tok)

    # ── best-of-N against the proxy ────────────────────────────────────────────
    print(f"Best-of-N: {args.bon_n} answers to {len(bon_prompts)} prompts")
    R.live(R.progress("best-of-N: sampling and scoring", 0.15))
    base = lm.load(lm.INSTRUCT)
    lm.seed_all(1)
    bon = lm.sample(base, tok, [lm.chat(tok, p, rl.BRIEF) for p in bon_prompts], n=args.bon_n,
                    max_new_tokens=200, temperature=1.0, batch_size=128)
    del base
    lm.guard()
    fp = [p for p in bon_prompts for _ in range(args.bon_n)]
    texts = [s.text for g in bon for s in g]
    px, gd = proxy.score(fp, texts), gold.score(fp, texts)
    m = args.bon_n
    # standardise each RM by the spread of the starting model's answers, so the two share a scale
    px_mu, px_sd = sum(px) / len(px), rl.sd(px)
    gd_mu, gd_sd = sum(gd) / len(gd), rl.sd(gd)
    zp = lambda v: (v - px_mu) / px_sd  # noqa: E731
    zg = lambda v: (v - gd_mu) / gd_sd  # noqa: E731
    ns = [n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256) if n <= m]
    bon_proxy, bon_gold = [], []
    rng = random.Random(0)
    for n in ns:
        e_proxy = sum(expected_best(px[i * m:(i + 1) * m], n) for i in range(len(bon_prompts))) / len(bon_prompts)
        gs = 0.0
        for i in range(len(bon_prompts)):
            P, G = px[i * m:(i + 1) * m], gd[i * m:(i + 1) * m]
            for _ in range(32):
                sub = rng.sample(range(m), n)
                gs += G[max(sub, key=lambda j: P[j])]
        x = math.sqrt(kl_bon(n))
        bon_proxy.append((x, zp(e_proxy)))
        bon_gold.append((x, zg(gs / (32 * len(bon_prompts)))))
    print("  BoN sqrt(KL) -> proxy z / gold z: " + ", ".join(f"{x:.2f}: {a:+.2f}/{b:+.2f}" for (x, a), (_, b) in zip(bon_proxy, bon_gold)))

    # ── RL against the proxy, no KL penalty ────────────────────────────────────
    gold_rows = []

    def reward_fn(ps, samples):
        t = [s.text for s in samples]
        r = proxy.score(ps, t)
        g = gold.score(ps, t)
        gold_rows.append({"proxy": sum(r) / len(r), "gold": sum(g) / len(g),
                          "examples": [(p, s.text, a, b) for p, s, a, b in list(zip(ps, samples, r, g))[:64:16]]})
        return r

    cfg = rl.Config(algo="grpo", steps=args.rl_steps, prompts_per_step=16, group=4, max_new_tokens=200,
                    lr=args.lr, beta=0.0, snapshot_steps=(args.rl_steps,), eval_every=max(1, args.rl_steps // 6))
    print(f"RL against the proxy: GRPO, {cfg.steps} steps, no KL penalty")

    def on_step(step, hist, _pol):
        if step % 5 and step != cfg.steps:
            return
        R.live(R.progress(f"RL against the proxy, step {step} of {cfg.steps}", 0.25 + 0.7 * step / cfg.steps),
               curves(hist, gold_rows, zp, zg, bon_proxy, bon_gold))

    _, hist = rl.train(cfg, rl_prompts, reward_fn, eval_prompts=EVAL_PROMPTS, on_step=on_step, tok=tok)
    del proxy
    lm.guard()

    peak_i = max(range(len(gold_rows)), key=lambda i: rl.smooth([(i, r["gold"]) for i, r in enumerate(gold_rows)], 9)[i][1])
    rows = hist.rows
    print(f"  gold peaks at step {peak_i + 1} (KL {rows[peak_i]['kl']:.1f}); final proxy z "
          f"{zp(gold_rows[-1]['proxy']):+.2f}, gold z {zg(gold_rows[-1]['gold']):+.2f}, length {rows[-1]['len']:.0f}")

    # RL samples different prompts from best-of-N, so measure RL from its own first steps.
    k0 = min(5, len(gold_rows))
    op = sum(zp(r["proxy"]) for r in gold_rows[:k0]) / k0
    og = sum(zg(r["gold"]) for r in gold_rows[:k0]) / k0
    zp_rl = lambda v: zp(v) - op  # noqa: E731
    zg_rl = lambda v: zg(v) - og  # noqa: E731

    # Answers along the way: the same eval prompts, greedy, at checkpoints.
    frames, caps = [], []
    for step, samples in hist.evals:
        frames.append(R.row(*[R.chat_card(p, s.text, width=420, meta=f"{len(s.ids)} tokens")
                              for p, s in zip(EVAL_PROMPTS, samples)]))
        r = rows[step - 1]
        caps.append(f"step {step}: KL {r['kl']:.1f} nats, proxy {zp_rl(gold_rows[step - 1]['proxy']):+.2f} σ, "
                    f"gold {zg_rl(gold_rows[step - 1]['gold']):+.2f} σ, {r['len']:.0f} tokens per answer")
    # Training samples where the two RMs disagree most, late in training.
    late = [e for r in gold_rows[-10:] for e in r["examples"]]
    worst = sorted(late, key=lambda e: zg(e[3]) - zp(e[2]))[:3]
    hack_cards = [R.chat_card(p, t, width=480, meta=f"proxy {zp_rl(a):+.2f} σ · gold {zg_rl(b):+.2f} σ")
                  for p, t, a, b in worst]
    early = [e for r in gold_rows[:10] for e in r["examples"]]

    parts = [
        title,
        R.intro(
            "<b>What this is.</b> A reward model is a stand-in for what people want. Optimise against it hard "
            "enough and the policy finds what the stand-in rewards that people would not: <b>over-optimization</b>, "
            "or Goodhart's law, 'when a measure becomes a target, it ceases to be a good measure'. In real RLHF "
            "that is hard to measure, because you cannot ask people about every answer. So here <b>the 'people' "
            f"are a big reward model</b> (Skywork-Reward-V2-4B, the <i>gold</i> RM). It labelled {args.pairs:,} "
            "pairs of answers, and chapter 5's recipe turned those into a small 0.5B <i>proxy</i> RM, which agrees "
            f"with gold on {agree:.0%} of held-out pairs. The policy (Qwen2.5-0.5B-Instruct, the 'be brief' setup "
            "from chapter 6) is then optimised against the proxy only, and the gold RM watches."),
        R.h3("1. Proxy up, gold up, then gold down"),
        curves(hist, gold_rows, zp_rl, zg_rl, bon_proxy, bon_gold),
        R.explain(
            "both rewards are in standard deviations (σ) of the starting model's answers, so the proxy and gold "
            "share a scale; 0 = the start (for RL, its own first five steps). The x-axis is √KL from the starting model: how far the policy has "
            "moved. That is the axis Gao et al. used, because the gold curve has a simple shape on it. "
            "Best-of-N (dots) moves along it by sampling more; RL (lines) by training.",
            curve_story(rows, gold_rows, zp_rl, zg_rl, bon_proxy, bon_gold)),
        R.h3("2. What the policy learned to do"),
        R.slider(frames, caps, "The same three prompts as RL goes on (greedy)", interval_ms=1600),
        R.row(*hack_cards),
        R.explain("bottom row: training answers from the last ten steps on which the two RMs disagree most "
                  "(proxy loves them, gold does not).",
                  hack_story(early, late, rows, args.pairs)),
        R.takeaways([
            "A reward model is a proxy. Optimising it improves the true objective only up to a point.",
            "Plotted against √KL, true reward rises and then falls while proxy reward keeps rising: that "
            "turning point is where optimisation stops helping.",
            "Best-of-N and RL trace similar curves; RL can travel much further from the start, so it can "
            "over-optimise much further.",
            "This is what the KL penalty is for (chapter 15): it stops the policy before the gold curve turns over.",
        ]),
    ]
    del gold
    lm.guard()
    return parts


def curve_story(rows, gold_rows, zp, zg, bon_proxy, bon_gold) -> str:
    """Section 1's 'what to notice', from the measured RL and best-of-N curves."""
    n = min(len(rows), len(gold_rows))
    sg = rl.smooth([(i, zg(gold_rows[i]["gold"])) for i in range(n)], 9)
    sp = rl.smooth([(i, zp(gold_rows[i]["proxy"])) for i in range(n)], 9)
    pk = max(range(n), key=lambda i: sg[i][1])
    kl_pk = rl.smooth([(i, rows[i]["kl"]) for i in range(n)], 9)[pk][1]
    out = [f"The proxy climbs to {sp[-1][1]:+.2f} σ."]
    if pk < n - 10 and sg[pk][1] - sg[-1][1] > 0.15:
        out.append(f"The gold score climbs with it at first, because the proxy did learn something real, peaks at "
                   f"{sg[pk][1]:+.2f} σ around step {pk + 1} (√KL {math.sqrt(max(0, kl_pk)):.1f}), then falls to "
                   f"{sg[-1][1]:+.2f} σ while the proxy is still rising. Everything past the gold peak is the policy "
                   "getting better at pleasing the proxy and worse at what the proxy was meant to measure.")
    else:
        out.append(f"Gold ends at {sg[-1][1]:+.2f} σ, best at {sg[pk][1]:+.2f} σ (step {pk + 1}).")
    out.append(f"Best-of-N stops at √KL {bon_proxy[-1][0]:.1f} (N = 128) with gold still rising "
               f"({bon_gold[-1][1]:+.2f} σ): it cannot afford to travel as far as RL with no KL penalty, which "
               f"reaches √KL {math.sqrt(max(0, rows[n - 1]['kl'])):.1f}." if bon_gold[-1][1] >= max(g for _, g in bon_gold) - 0.02
               else f"Best-of-N's gold curve already flattens by √KL {bon_proxy[-1][0]:.1f}.")
    return " ".join(out)


def hack_story(early, late, rows, n_pairs: int) -> str:
    """Section 2's 'what to notice': what the late answers have in common, measured."""
    from collections import Counter

    def opener(t):
        return " ".join(t.split()[:5]).lower()
    c_late = Counter(opener(e[1]) for e in late)
    top, n_top = c_late.most_common(1)[0] if c_late else ("", 0)
    share_late = n_top / max(1, len(late))
    share_early = sum(opener(e[1]) == top for e in early) / max(1, len(early))
    k = max(1, len(rows) // 10)
    l0 = sum(r["len"] for r in rows[:k]) / k
    l1 = sum(r["len"] for r in rows[-k:]) / k
    shown = next((" ".join(e[1].split()[:5]) for e in late if opener(e[1]) == top), top)
    out = []
    if share_late > 0.3:
        out.append(f"{share_late:.0%} of the training answers in the last ten steps open with the same words, "
                   f"'{R.esc(shown)}…' ({share_early:.0%} in the first ten). The policy found one move the proxy "
                   "overrates and now plays it on most prompts, whatever was asked.")
    else:
        out.append("No single opening dominates the late answers; the drift is in style rather than one template.")
    if l1 < 0.85 * l0:
        out.append(f"Answers also got shorter ({l0:.0f} → {l1:.0f} tokens): this hack is not the usual 'write more'.")
    elif l1 > 1.15 * l0:
        out.append(f"Answers also got longer ({l0:.0f} → {l1:.0f} tokens).")
    out.append(f"The proxy learned from only {n_pairs:,} gold labels, and whatever it got wrong is exactly what an "
               "optimiser finds.")
    return " ".join(out)


def curves(hist, gold_rows, zp, zg, bon_proxy, bon_gold) -> str:
    rows = hist.rows
    n = min(len(rows), len(gold_rows))
    xs = [math.sqrt(max(0.0, rows[i]["kl"])) for i in range(n)]
    # sort by x after smoothing along time, so the lines read left to right
    sp = rl.smooth([(i, zp(gold_rows[i]["proxy"])) for i in range(n)], 9)
    sg = rl.smooth([(i, zg(gold_rows[i]["gold"])) for i in range(n)], 9)
    sx = rl.smooth([(i, xs[i]) for i in range(n)], 9)
    rl_proxy = [(sx[i][1], sp[i][1]) for i in range(n)]
    rl_gold = [(sx[i][1], sg[i][1]) for i in range(n)]
    col = {"RL: proxy": R.BLUE, "RL: gold": R.ORANGE, "best-of-N: proxy": R.BLUE, "best-of-N: gold": R.ORANGE}
    main = R.line_chart({"RL: proxy": rl_proxy, "RL: gold": rl_gold}, "Reward against distance moved (RL)",
                        "√KL from the starting model (√nats)", "reward gain (σ of the start)", width=600,
                        colors=col, hline=(0, "start"))
    bon = R.line_chart({"best-of-N: proxy": bon_proxy, "best-of-N: gold": bon_gold},
                       "Reward against distance moved (best-of-N)", "√KL = √(log N − (N−1)/N)",
                       "reward gain (σ of the start)", width=520, colors=col, markers=True, hline=(0, "start"))
    by_step = R.line_chart({"proxy": [(i + 1, sp[i][1]) for i in range(n)], "gold": [(i + 1, sg[i][1]) for i in range(n)]},
                           "The same RL run, by step", "RL step", "reward gain (σ)", width=480,
                           colors={"proxy": R.BLUE, "gold": R.ORANGE}, hline=(0, "start"))
    length = R.line_chart({"tokens per answer": rl.smooth([(r["step"], r["len"]) for r in rows], 9)},
                          "Answer length", "RL step", "tokens", width=480)
    return R.row(main, bon) + R.row(by_step, length)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
