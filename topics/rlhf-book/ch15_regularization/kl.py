"""Chapter 15: regularization, the KL penalty as a dial.

Chapter 14 showed RL with no KL penalty over-optimising a proxy reward model. Here the
same setup (gold RM playing the humans, a 0.5B proxy trained on its labels) is run at
several KL coefficients beta. Each run optimises

    proxy reward - beta * KL(policy || start)

and the gold RM measures what that bought. Also looked at: WHERE the KL is spent, token
by token, and the two common ways of estimating KL from samples (k1 and k3).

    python -m ch15_regularization.kl                   # about 90 minutes
    python -m ch15_regularization.kl --betas 0,0.1 --steps 60
"""

from __future__ import annotations

import argparse
import logging
import math

import torch

import lm
import report as R
import rl
from ch06_policy_gradient.pg import load_prompts
from ch14_overoptimization.overopt import GOLD, build_proxy

log = logging.getLogger(__name__)


def dial_story(dial) -> str:
    """Section 1's 'what to notice', from [(beta, kl, proxy, gold, len, gold se), ...]."""
    dial = sorted(dial)
    best = max(dial, key=lambda d: d[3])
    loose, tight = dial[0], dial[-1]
    near = [d for d in dial if d is not best and best[3] - d[3] < 2 * (best[5] ** 2 + d[5] ** 2) ** 0.5]
    tied = sorted([best] + near)
    if near:
        out = [f"The top gold rewards, " + ", ".join(f"β = {d[0]:g} ({d[3]:+.2f} σ)" for d in tied)
               + f", are within noise of each other (each about ±{max(d[5] for d in tied):.2f} σ, from the "
               "step-to-step spread): this run cannot pick one of them."]
    else:
        out = [f"The best gold reward comes from β = {best[0]:g} ({best[3]:+.2f} σ at {best[1]:.1f} nats of KL, "
               f"±{best[5]:.2f})."]
    if loose not in tied:
        verdict = ("as in chapter 14, it over-optimises: gold ends below the start" if loose[3] < 0 else
                   "the extra distance bought proxy reward, not gold: the first stage of chapter 14's curve")
        out.append(f"β = {loose[0]:g} travels furthest ({loose[1]:.1f} nats) and gets the highest proxy reward "
                   f"({loose[2]:+.2f} σ) but only {loose[3]:+.2f} σ of gold; {verdict}.")
    if tight not in tied:
        out.append(f"β = {tight[0]:g} pins the policy near the start ({tight[1]:.1f} nats): gold {tight[3]:+.2f} σ, "
                   "safe but leaving reward on the table.")
    if loose[4] > 1.4 * tight[4]:
        out.append(f"With no leash the answers also balloon ({loose[4]:.0f} tokens vs {tight[4]:.0f}).")
    out.append("Which β wins depends on the reward model, the data and the learning rate, which is why it is one "
               "of the most tuned numbers in RLHF.")
    return " ".join(out)


def dial_take(dial) -> str:
    """The β takeaway, worded from this run's dial instead of the textbook's expectation."""
    dial = sorted(dial)
    best = max(dial, key=lambda d: d[3])
    loose, tight = dial[0], dial[-1]
    below = lambda d: best[3] - d[3] > 2 * (best[5] ** 2 + d[5] ** 2) ** 0.5  # noqa: E731
    if loose[3] < 0:
        lo = f"Too small and the policy over-optimises: β = {loose[0]:g} ended below the start on gold."
    elif below(loose):
        lo = f"Too small and the extra distance buys proxy reward, not gold (β = {loose[0]:g}: {loose[1]:.0f} nats)."
    else:
        lo = (f"With no leash the policy travelled furthest ({loose[1]:.0f} nats) yet held up on gold in this run; "
              "chapter 14 shows where that road ends.")
    hi = (f"Too large and it learns less (β = {tight[0]:g}: gold {tight[3]:+.2f} σ)." if below(tight) else
          f"Even β = {tight[0]:g} kept up on gold here.")
    return f"β trades proxy reward for staying close. {lo} {hi}"


def spend_story(kl_lo, kl_hi, lo_b, hi_b) -> str:
    def top_share(kl):
        m = sorted((max(0.0, x) for x in kl), reverse=True)
        return sum(m[:max(1, len(m) // 10)]) / (sum(m) or 1.0)
    lead = "KL is not spread evenly." if min(top_share(kl_lo), top_share(kl_hi)) > 0.25 else "How evenly is it spread?"
    return (f"{lead} In the β = {lo_b:g} answer the top 10% of tokens carry {top_share(kl_lo):.0%} "
            f"of the drift; in the β = {hi_b:g} answer, {top_share(kl_hi):.0%} (an even spread would be 10%). The "
            f"looser run's answer costs {sum(kl_lo):.1f} nats in total, the tighter one's {sum(kl_hi):.1f}. "
            "Hover the darkest tokens to see which choices the policy now makes far more often than the starting "
            "model would.")


def estimator_story(k1, k3) -> str:
    neg = sum(x < 0 for x in k1) / max(1, len(k1))
    m1, m3 = sum(k1) / max(1, len(k1)), sum(k3) / max(1, len(k3))
    d = [a - b for a, b in zip(k1, k3)]
    md = sum(d) / max(1, len(d))
    se = (sum((x - md) ** 2 for x in d) / max(1, len(d) - 1)) ** 0.5 / max(1, len(d)) ** 0.5
    agree = abs(md) < 2 * se
    return (f"k1 (the plain log-ratio) is unbiased but negative on {neg:.0%} of these tokens, which makes it noisy "
            f"as a per-token penalty. k3 has the same expected value and is never negative. Here they average "
            f"{m1:.3f} and {m3:.3f} nats per token over {len(d):,} tokens"
            + (f", the same within noise (difference ±{se:.3f})." if agree else
               f", a gap of {m3 - m1:+.3f} against noise of ±{se:.3f}: they agree only in expectation, and "
               "tokens from the same answer are correlated, so this sample is smaller than its token count.")
            + " GRPO puts k3 in its loss; the PPO recipes put k1 in the reward.")


def kl_strip(sample, label) -> str:
    toks, kl = sample["tokens"], sample["kl"]
    vmax = max(1e-6, sorted(abs(x) for x in kl)[int(0.97 * (len(kl) - 1))])
    return R.tokens(toks, kl, vmax=vmax, label=f"{label}: KL spent on this answer = {sum(kl):.1f} nats",
                    tips=[f"log π − log π_ref = {x:+.2f}" for x in kl])


@torch.no_grad()
def estimators(policy, tok, prompts, n=64):
    """Per-token k1 = log(pi/ref) and k3 = (ref/pi) - 1 - log(ref/pi) on the policy's own
    samples. Both average to the true KL; k3 is never negative, k1 often is."""
    ref = lm.load(lm.INSTRUCT)
    out = lm.sample(policy, tok, [lm.chat(tok, p, rl.BRIEF) for p in prompts[:n]], n=1, max_new_tokens=200)
    s = [g[0] for g in out if g[0].ids]
    ids, attn, cmask = lm.pad_batch([(x.prompt_ids, x.ids) for x in s], tok.pad_token_id)
    lp, lr = lm.token_logprobs(policy, ids, attn), lm.token_logprobs(ref, ids, attn)
    log_ratio = (lp - lr)[cmask.bool()]
    k1 = log_ratio
    k3 = torch.exp(-log_ratio) - 1 + log_ratio
    del ref
    lm.guard()
    return k1.tolist(), k3.tolist()


def hist_svg(values, title, color, lo=-2.0, hi=2.0, bins=40) -> str:
    W, H, L, B = 440, 190, 40, 30
    counts = [0] * bins
    for v in values:
        k = int((min(max(v, lo), hi - 1e-9) - lo) / (hi - lo) * bins)
        counts[k] += 1
    cmax = max(counts) or 1
    bw = (W - L - 10) / bins
    g = [f'<rect width="{W}" height="{H}" rx="6" fill="{R.SURFACE}"/>']
    for k, c in enumerate(counts):
        h = math.sqrt(c / cmax) * (H - B - 24)
        x0 = lo + (hi - lo) * k / bins
        g.append(f'<rect x="{L + k * bw + 1:.1f}" y="{H - B - h:.1f}" width="{bw - 2:.1f}" height="{h:.1f}" rx="2" '
                 f'fill="{color}"><title>{x0:+.2f}: {c} tokens</title></rect>')
    for v in (lo, lo / 2, 0, hi / 2, hi):
        x = L + (v - lo) / (hi - lo) * (W - L - 10)
        g.append(f'<text x="{x:.1f}" y="{H - B + 14}" fill="{R.MUTED}" font-size="11" text-anchor="middle">{v:+g}</text>')
    neg = sum(v < 0 for v in values) / max(1, len(values))
    mean = sum(values) / max(1, len(values))
    g.append(f'<text x="{L}" y="16" fill="{R.INK2}" font-size="12">{R.esc(title)}: mean {mean:+.3f}, '
             f'{neg:.0%} negative</text>')
    return f'<svg width="{W}" height="{H}" style="max-width:100%">{"".join(g)}</svg>'


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--betas", default="0,0.02,0.1,0.3")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--pairs", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-6)
    args = ap.parse_args(argv)
    lm.guard()
    title = "<h2>Chapter 15: Regularization (the KL penalty)</h2>"
    R.set_live_title(title)
    betas = [float(b) for b in args.betas.split(",")]
    prompts = load_prompts(args.pairs + 300 + 3000, seed=14)
    rm_prompts, rl_prompts = prompts[:args.pairs + 300], prompts[args.pairs + 300:]
    gold = lm.RewardModel(GOLD)
    tok = lm.tokenizer(lm.INSTRUCT)
    print(f"Proxy RM from {args.pairs} gold labels (chapter 14's recipe)")
    R.live(R.progress("building the proxy reward model", 0.02))
    proxy, agree = build_proxy(gold, rm_prompts, args.pairs, tok=tok)

    # one batch of start-model answers fixes the sigma scale for every run
    base = lm.load(lm.INSTRUCT)
    lm.seed_all(3)
    start = lm.sample(base, tok, [lm.chat(tok, p, rl.BRIEF) for p in rl_prompts[:256]], n=1, max_new_tokens=200)
    del base
    lm.guard()
    sp = proxy.score(rl_prompts[:256], [g[0].text for g in start])
    sg = gold.score(rl_prompts[:256], [g[0].text for g in start])
    zp = lambda v: (v - sum(sp) / len(sp)) / rl.sd(sp)  # noqa: E731
    zg = lambda v: (v - sum(sg) / len(sg)) / rl.sd(sg)  # noqa: E731

    runs = {}
    for k, beta in enumerate(betas):
        golds = []

        def reward_fn(ps, samples, golds=golds):
            t = [s.text for s in samples]
            r = proxy.score(ps, t)
            golds.append((sum(r) / len(r), sum(gold.score(ps, t)) / len(t)))
            return r

        cfg = rl.Config(algo="grpo", steps=args.steps, prompts_per_step=16, group=4, max_new_tokens=200,
                        lr=args.lr, beta=beta, snapshot_steps=(args.steps,), eval_every=10 ** 9, seed=0)
        print(f"beta = {beta}: GRPO, {cfg.steps} steps")

        def on_step(step, hist, _pol, beta=beta, k=k, golds=golds):
            if step % 10 == 0:
                live = {**runs, beta: (hist, golds)}
                R.live(R.progress(f"β = {beta:g} ({k + 1} of {len(betas)}), step {step}", (k + step / cfg.steps) / len(betas)),
                       charts(live, zp, zg))

        policy, hist = rl.train(cfg, rl_prompts, reward_fn, on_step=on_step, tok=tok)
        if beta == max(betas):
            k1, k3 = estimators(policy, tok, rl_prompts[-64:])
        runs[beta] = (hist, golds)
        t = max(1, len(golds) // 3)
        print(f"  beta {beta}: last-third KL {rl.best_of(hist.rows, 'kl'):.1f}, proxy {zp(sum(p for p, _ in golds[-t:]) / t):+.2f}, "
              f"gold {zg(sum(g for _, g in golds[-t:]) / t):+.2f}")
        del policy
        lm.guard()
    del proxy, gold
    lm.guard()

    table_rows = []
    for beta, (hist, golds) in runs.items():
        t = max(1, len(golds) // 3)
        table_rows.append([f"β = {beta:g}", f"{rl.best_of(hist.rows, 'kl'):.1f}",
                           f"{zp(sum(p for p, _ in golds[-t:]) / t):+.2f}", f"{zg(sum(g for _, g in golds[-t:]) / t):+.2f}",
                           f"{rl.best_of(hist.rows, 'len'):.0f}"])
    dial = []
    for beta, (hist, golds) in runs.items():
        t = max(1, len(golds) // 3)
        g = [x for _, x in golds[-t:]]
        gm = sum(g) / t
        gse = (sum((x - gm) ** 2 for x in g) / max(1, t - 1)) ** 0.5 / t ** 0.5
        dial.append((beta, rl.best_of(hist.rows, "kl"), zp(sum(p for p, _ in golds[-t:]) / t),
                     zg(gm), rl.best_of(hist.rows, "len"), zg(gm + gse) - zg(gm)))
    lo_b, hi_b = min(betas), max(betas)
    strips = R.row(kl_strip(runs[lo_b][0].snapshots[args.steps]["samples"][0], f"β = {lo_b:g}, last step"),
                   kl_strip(runs[hi_b][0].snapshots[args.steps]["samples"][0], f"β = {hi_b:g}, last step"))

    parts = [
        title,
        R.intro(
            "<b>What this is.</b> Chapter 14 let the policy chase a proxy reward model with nothing holding it "
            "back, and the true (gold) reward fell. The standard fix is the <b>KL penalty</b>: every rollout's "
            "reward becomes <code>proxy reward − β · KL(policy ‖ start)</code>, so each nat the policy drifts "
            "from where it began has a price. β is a dial between 'optimise the reward model' and 'stay the "
            f"model you were'. Same setup as chapter 14 (gold = Skywork-Reward-V2-4B playing the humans, a 0.5B "
            f"proxy that agrees with it on {agree:.0%} of held-out pairs), run at β = "
            + ", ".join(f"{b:g}" for b in betas) + f", {args.steps} GRPO steps each."),
        R.h3("1. The dial"),
        charts(runs, zp, zg),
        R.table(["", "KL (nats per answer)", "proxy reward (σ)", "gold reward (σ)", "tokens"], table_rows,
                caption="averages over the last third of each run; rewards in σ of the start model's answers"),
        R.explain(
            "left: gold reward over training for each β. Right: the same runs as a reward-vs-KL path, gold "
            "only. 0 is the start model's average.",
            dial_story(dial)),
        R.h3("2. Where the KL is spent"),
        strips,
        R.scale_legend("less likely than at the start", "more likely"),
        R.explain("one training answer from the last step of the loosest and the tightest run. Each token is "
                  "shaded by log π − log π_ref: how much more likely the trained policy made it.",
                  spend_story(runs[lo_b][0].snapshots[args.steps]["samples"][0]["kl"],
                              runs[hi_b][0].snapshots[args.steps]["samples"][0]["kl"], lo_b, hi_b)),
        R.h3("3. Estimating KL from samples"),
        R.row(hist_svg(k1, "k1 = log(π/π_ref) per token", R.BLUE),
              hist_svg(k3, "k3 = r − 1 − log r, r = π_ref/π", R.AQUA, lo=0.0, hi=2.0)),
        R.explain(
            f"the per-token values of two KL estimators on 64 answers from the β = {max(betas):g} policy (heights are "
            "square-root scaled so the tails show).",
            "the true KL is an average over every token the model <i>could</i> have written; training only sees "
            "the ones it did write. " + estimator_story(k1, k3)),
        R.takeaways([
            "The KL penalty turns RLHF into 'improve the reward, but pay for every nat you move'.",
            dial_take(dial),
            "KL is spent on a few tokens, not spread evenly across the answer.",
            "KL is estimated from samples, and the estimator matters: k1 can go negative per token, k3 cannot.",
        ]),
    ]
    return parts


def charts(runs, zp, zg) -> str:
    cols = [R.MUTED, R.ORANGE, R.BLUE, R.AQUA, R.VIOLET, R.MAGENTA]
    by_step, path = {}, {}
    colors = {}
    for i, (beta, (hist, golds)) in enumerate(sorted(runs.items())):
        name = f"β = {beta:g}"
        colors[name] = cols[i % len(cols)]
        g = rl.smooth([(j + 1, zg(x)) for j, (_, x) in enumerate(golds)], 9)
        by_step[name] = g
        kl = rl.smooth([(r["step"], r["kl"]) for r in hist.rows], 9)
        n = min(len(g), len(kl))
        path[name] = [(max(0.0, kl[j][1]), g[j][1]) for j in range(n)]
    return R.row(
        R.line_chart(by_step, "Gold reward during training", "RL step", "gold reward (σ of the start)", width=560,
                     colors=colors, hline=(0, "start")),
        R.line_chart(path, "Gold reward vs KL spent", "KL from the start (nats per answer)", "gold reward (σ)",
                     width=560, colors=colors, hline=(0, "start")))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
