"""Chapter 9: rejection sampling and best-of-N.

The simplest way to use a reward model: sample several answers, keep the best.
  - Best-of-N at inference: draw N, return the highest-scoring one. No training at all;
    costs N times the compute per answer. Its distance from the base model is known in
    closed form: KL(best-of-N || base) = log N - (N - 1) / N.
  - Rejection sampling fine-tuning: do best-of-N on many training prompts, then SFT the
    model on the winners, so one sample is (hopefully) as good as the best of several.
    Repeat for more rounds (Llama 2 did this before PPO).

A control isolates what the selection is worth: the same SFT on a RANDOM one of the N
answers. Answers are picked by Skywork-Reward-V2-0.6B and also judged by its 1.7B sibling.

    python -m ch09_rejection_sampling.rejection        # about 25 minutes
"""

from __future__ import annotations

import argparse
import logging
import math
import random


import lm
import report as R
import rl
from ch04_sft.sft import train as sft_train
from ch06_policy_gradient.pg import load_prompts
from ch08_dpo.dpo import JUDGE_RM

log = logging.getLogger(__name__)


def expected_best(scores: list[float], n: int) -> float:
    """E[max of n draws without replacement] from m scored samples, exactly: the i-th
    smallest is the max of a random n-subset with probability C(i-1, n-1) / C(m, n)."""
    s = sorted(scores)
    m = len(s)
    total = math.comb(m, n)
    return sum(s[i] * math.comb(i, n - 1) for i in range(n - 1, m)) / total


def kl_bon(n: int) -> float:
    return math.log(n) - (n - 1) / n


def sample_all(policy, tok, prompts, n, max_new=200, temperature=1.0, seed=0):
    lm.seed_all(seed)
    return lm.sample(policy, tok, [lm.chat(tok, p, rl.BRIEF) for p in prompts], n=n, max_new_tokens=max_new,
                     temperature=temperature, batch_size=128)


def ranked_cards(prompt, samples, scores, judge_scores, k: int = 8) -> str:
    order = sorted(range(len(samples)), key=lambda i: -scores[i])
    picks = order[:3] + order[len(order) // 2 - 1: len(order) // 2 + 1] + order[-3:]
    lo, hi = min(scores), max(scores)
    cards = []
    for rank, i in enumerate(picks):
        pos = order.index(i) + 1
        w = 100 * (scores[i] - lo) / (hi - lo + 1e-9)
        cards.append(
            f'<div class="chat" style="width:300px"><div class="m">rank {pos} of {len(samples)} · RM-0.6B '
            f'<b>{scores[i]:+.2f}</b> · judge {judge_scores[i]:+.2f}</div>'
            f'<div style="height:6px;background:{R.AXIS};border-radius:3px;margin:4px 0">'
            f'<div style="height:6px;width:{w:.0f}%;background:{R.BLUE};border-radius:3px"></div></div>'
            f'<div class="a" style="font-size:12px;max-height:160px;overflow:auto">{R.esc(samples[i].text)}</div></div>')
    return f'<div class="u" style="margin:6px 0">👤 {R.esc(prompt)}</div>' + R.row(*cards)


def bon_story(proxy_curve, gold_curve, len_curve) -> str:
    """Part 1's 'what to notice', from the measured best-of-N curves [(N, value), ...]."""
    steps = [b[1] - a[1] for a, b in zip(proxy_curve, proxy_curve[1:])]
    out = [f"Each doubling of N buys less proxy reward: {', '.join(f'{d:+.2f}' for d in steps)}. That is how the "
           "maximum of a bell curve grows (roughly like the square root of log N), while the KL cost, "
           f"log N − (N−1)/N, keeps climbing: {kl_bon(proxy_curve[-1][0]):.1f} nats at N = {proxy_curve[-1][0]}."]
    gp = proxy_curve[-1][1] - proxy_curve[0][1]
    gj = gold_curve[-1][1] - gold_curve[0][1]
    if gj > 0.8 * gp:
        out.append(f"The judge agrees: from N = 1 to {proxy_curve[-1][0]} the proxy gains {gp:+.2f} and the judge "
                   f"{gj:+.2f}. At this much selection the proxy's picks are genuinely better answers, not its own "
                   "quirks. Chapter 14 selects far harder, and that is where the two split.")
    else:
        out.append(f"The judge gains less ({gj:+.2f} against the proxy's {gp:+.2f}): part of what the proxy picks is "
                   "its own quirks. Chapter 14 pushes that gap until it breaks.")
    l0, l1 = len_curve[0][1], len_curve[-1][1]
    if l1 > 1.1 * l0:
        out.append(f"The picks get longer ({l0:.0f} → {l1:.0f} tokens): some of the proxy's taste is for length.")
    elif l1 < 0.9 * l0:
        out.append(f"The picks get shorter ({l0:.0f} → {l1:.0f} tokens): with the 'be brief' prompt, the proxy "
                   "favours answers that obey it, and the long ones are often the ones that ramble.")
    return " ".join(out)


def paired(a: list[float], b: list[float]) -> tuple[float, float]:
    """Mean of a − b over the same prompts, and its standard error."""
    d = [x - y for x, y in zip(a, b)]
    m = sum(d) / len(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(len(d) - 1, 1))
    return m, sd / math.sqrt(len(d))


def rs_story(judge_per: dict, rounds: int, bon8_gain: float | None, n_train: int, lens: dict) -> tuple[str, str]:
    """Part 2's 'what to notice' and its takeaway, from per-prompt judge scores of every checkpoint."""
    best, ctrl = "best of 8", "random of 8 (control)"
    start = judge_per["start"]
    out = []
    for r in range(1, rounds + 1):
        b, c = judge_per[f"{best}, round {r}"], judge_per[f"{ctrl}, round {r}"]
        d, se = paired(b, c)
        db, seb = paired(b, start)
        dc, sec = paired(c, start)
        verdict = ("a real gap" if abs(d) > 2 * se else "inside the noise")
        out.append(f"Round {r}: best-of-8 training moves the judge {db:+.2f} ± {seb:.2f} from the start, the control "
                   f"{dc:+.2f} ± {sec:.2f}; the selection is worth {d:+.2f} ± {se:.2f}, {verdict}.")
    b = judge_per[f"{best}, round {rounds}"]
    d, se = paired(b, judge_per[f"{ctrl}, round {rounds}"])
    db, seb = paired(b, start)
    if bon8_gain is not None and bon8_gain > 0 and db > 2 * seb:
        frac = db / bon8_gain
        out.append(f"Best-of-8 on the start model gains {bon8_gain:+.2f} on the judge over a single answer (section 1); "
                   f"after {rounds} round{'s' if rounds > 1 else ''} one answer from the trained model has "
                   + (f"{100 * frac:.0f}% of that gain (the dashed line): one answer now does part of what eight did."
                      if frac < 1 else "all of it (the dashed line): one answer now matches eight."))
    lb, lc, l0 = lens[f"{best}, round {rounds}"], lens[f"{ctrl}, round {rounds}"], lens["start"]
    if lb > 1.2 * l0 and lb > 1.1 * lc:
        out.append(f"Its answers also grew ({l0:.0f} → {lb:.0f} tokens, the control {lc:.0f}). Chapter 5 "
                   "found that Skywork's rewards rise with length, so part of the judge's gain may be length.")
    if d > 2 * se and db > 2 * seb:
        take = ("Rejection sampling distils best-of-N into the model with plain SFT, and the random-pick control "
                f"shows the gain ({d:+.2f} on the judge) comes from the selection, not from self-training.")
    elif d > 2 * se:
        take = ("The selection is worth something against the random-pick control, but neither run beats the start "
                "model: self-training on its own samples costs about as much as the selection gains.")
    else:
        take = ("Here rejection sampling does not clearly beat its random-pick control: at this scale, one epoch on "
                f"{n_train:,} self-picked answers moves the judge less than the noise. Without the control, any "
                "change would have been credited to the selection.")
    out.append("Rejection sampling only learns the <i>good</i> examples; RL (chapter 6) also pushes down the bad ones, "
               "which is part of why it usually goes further per sample.")
    return " ".join(out), take


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bon-prompts", type=int, default=64)
    ap.add_argument("--bon-n", type=int, default=64)
    ap.add_argument("--rs-prompts", type=int, default=1000)
    ap.add_argument("--rs-n", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--rs-temperature", type=float, default=0.7, help="sampling temperature for the training answers")
    ap.add_argument("--rs-lr", type=float, default=5e-6)
    ap.add_argument("--eval", type=int, default=128)
    args = ap.parse_args(argv)
    lm.guard()
    title = "<h2>Chapter 9: Rejection sampling and best-of-N</h2>"
    R.set_live_title(title)
    all_prompts = load_prompts(args.rs_prompts * args.rounds + args.bon_prompts + args.eval, seed=9)
    bon_prompts = all_prompts[:args.bon_prompts]
    eval_prompts = all_prompts[args.bon_prompts:args.bon_prompts + args.eval]
    rs_pool = all_prompts[args.bon_prompts + args.eval:]
    tok = lm.tokenizer(lm.INSTRUCT)
    base = lm.load(lm.INSTRUCT)

    # ── Part 1: best-of-N ──────────────────────────────────────────────────────
    print(f"Best-of-N: {args.bon_n} answers to each of {len(bon_prompts)} prompts")
    R.live(R.progress("Part 1: sampling for best-of-N", 0.05))
    bon = sample_all(base, tok, bon_prompts, args.bon_n)
    rm = lm.RewardModel()
    flat_p = [p for p in bon_prompts for _ in range(args.bon_n)]
    proxy = rm.score(flat_p, [s.text for g in bon for s in g])
    del rm
    lm.guard()
    judge = lm.RewardModel(JUDGE_RM)
    gold = judge.score(flat_p, [s.text for g in bon for s in g])
    del judge
    lm.guard()
    m = args.bon_n
    ns = [n for n in (1, 2, 4, 8, 16, 32, 64) if n <= m]
    per_prompt = [(proxy[i * m:(i + 1) * m], gold[i * m:(i + 1) * m]) for i in range(len(bon_prompts))]
    proxy_curve, gold_curve, len_curve = [], [], []
    lens = [[len(s.ids) for s in g] for g in bon]
    for n in ns:
        proxy_curve.append((n, sum(expected_best(p, n) for p, _ in per_prompt) / len(per_prompt)))
        # the judge's score OF the answer the proxy picked, averaged over random n-subsets
        gsum = lsum = 0.0
        rng = random.Random(n)
        for (p, g), L in zip(per_prompt, lens):
            for _ in range(64):
                sub = rng.sample(range(m), n)
                best = max(sub, key=lambda i: p[i])
                gsum += g[best]
                lsum += L[best]
        gold_curve.append((n, gsum / (64 * len(per_prompt))))
        len_curve.append((n, lsum / (64 * len(per_prompt))))
    print("  n, E[best proxy], judge of the pick, length: " +
          ", ".join(f"{n}: {a:+.2f}/{b:+.2f}/{c:.0f}" for (n, a), (_, b), (_, c) in zip(proxy_curve, gold_curve, len_curve)))
    show = max(range(len(bon_prompts)), key=lambda i: max(per_prompt[i][0]) - min(per_prompt[i][0]))
    cards = ranked_cards(bon_prompts[show], bon[show], per_prompt[show][0], per_prompt[show][1])

    # ── Part 2: rejection sampling fine-tuning ─────────────────────────────────
    rm = lm.RewardModel()
    evals = {}

    def evaluate(name, model):
        out = sample_all(model, tok, eval_prompts, 1, temperature=0.7, seed=123)
        evals[name] = [g[0] for g in out]

    evaluate("start", base)
    del base
    lm.guard()
    policies = {"best of 8": lm.load(lm.INSTRUCT, train=True), "random of 8 (control)": lm.load(lm.INSTRUCT, train=True)}
    rs_stats = []
    for rnd in range(args.rounds):
        prompts = rs_pool[rnd * args.rs_prompts:(rnd + 1) * args.rs_prompts]
        for name, pol in policies.items():
            print(f"Rejection sampling round {rnd + 1}, {name}: {args.rs_n} answers to {len(prompts)} prompts")
            R.live(R.progress(f"Part 2, round {rnd + 1}: {name}", 0.3 + 0.6 * rnd / args.rounds))
            groups = sample_all(pol, tok, prompts, args.rs_n, temperature=args.rs_temperature, seed=1000 + rnd)
            fp = [p for p in prompts for _ in range(args.rs_n)]
            sc = rm.score(fp, [s.text for g in groups for s in g])
            rng = random.Random(rnd)
            data, kept = [], []
            for i, g in enumerate(groups):
                s = sc[i * args.rs_n:(i + 1) * args.rs_n]
                j = max(range(len(g)), key=lambda k: s[k]) if name == "best of 8" else rng.randrange(len(g))
                if g[j].ids and g[j].finished:
                    data.append((g[j].prompt_ids, g[j].ids))
                    kept.append(s[j])
            rs_stats.append((rnd + 1, name, sum(kept) / len(kept), sum(sc) / len(sc), len(data)))
            print(f"  kept {len(data)} answers, mean RM {sum(kept) / len(kept):+.2f} (all samples {sum(sc) / len(sc):+.2f})")
            sft_train(pol, tok, data, epochs=1.0, lr=args.rs_lr)
        for name, pol in policies.items():
            evaluate(f"{name}, round {rnd + 1}", pol)
    for pol in policies.values():
        del pol
    del policies
    lm.guard()
    sc_rows = {}
    for name, gens in evals.items():
        sc = rm.score(eval_prompts, [g.text for g in gens])
        sc_rows[name] = [sum(sc) / len(sc)]
    del rm
    lm.guard()
    judge = lm.RewardModel(JUDGE_RM)
    judge_per = {}
    for name, gens in evals.items():
        sc = judge.score(eval_prompts, [g.text for g in gens])
        judge_per[name] = sc
        sc_rows[name] += [sum(sc) / len(sc), sum(len(g.ids) for g in gens) / len(gens)]
        print(f"  {name:32s} RM-0.6B {sc_rows[name][0]:+.2f}  judge {sc_rows[name][1]:+.2f}  len {sc_rows[name][2]:.0f}")
    del judge
    lm.guard()

    bon8 = dict(proxy_curve).get(8)
    bon8_gold = dict(gold_curve).get(8)
    bon8_gain = bon8_gold - dict(gold_curve)[1] if bon8_gold is not None else None
    story_rs, take_rs = rs_story(judge_per, args.rounds, bon8_gain, args.rs_prompts,
                                 {k: v[2] for k, v in sc_rows.items()})
    gp = proxy_curve[-1][1] - proxy_curve[0][1]
    gj = gold_curve[-1][1] - gold_curve[0][1]
    take_judge = (f"Every best-of-N pick is only as good as the reward model's taste. Here a second judge agrees "
                  f"({gj:+.2f} against the proxy's {gp:+.2f} up to N = {proxy_curve[-1][0]}); chapter 14 shows "
                  "where that stops." if gj > 0.8 * gp else
                  f"Every best-of-N pick is only as good as the reward model's taste: a second judge gains "
                  f"{gj:+.2f} where the proxy gains {gp:+.2f}.")
    rs_curve = {k: [(0, sc_rows["start"][1])] + [(r, sc_rows[f"{k}, round {r}"][1]) for r in range(1, args.rounds + 1)]
                for k in ("best of 8", "random of 8 (control)")}
    parts = [
        title,
        R.intro(
            "<b>What this is.</b> The simplest use of a reward model: <b>sample several answers and keep the "
            "best</b>. At inference that is <b>best-of-N</b>, no training at all. For training it is "
            "<b>rejection sampling</b>: best-of-N on many prompts, then fine-tune the model on the winners (SFT, "
            "chapter 4), so a single answer becomes as good as the best of several. Setup as in chapter 6: "
            "Qwen2.5-0.5B-Instruct with a 'be brief' system prompt; answers picked by Skywork-Reward-V2-0.6B "
            "(the <i>proxy</i>), and also scored by its bigger 1.7B sibling (the <i>judge</i>), which never "
            "picks anything."),
        R.h3("1. Best-of-N"),
        cards,
        R.explain(f"{args.bon_n} answers to one prompt, sorted by the proxy reward. Shown: the top three, the "
                  "middle two and the bottom three, with the proxy's score and the judge's.",
                  "the spread between a model's best and worst answer to the same prompt is large. Best-of-N "
                  "just harvests it."),
        R.row(
            R.line_chart({"proxy reward of the pick (what is maximised)": proxy_curve,
                          "judge reward of the same pick": gold_curve},
                         "Best-of-N: reward of the chosen answer", "N (answers sampled)", "reward", width=560,
                         logx=True, markers=True),
            R.line_chart({"KL(best-of-N ‖ base) = log N − (N−1)/N": [(n, kl_bon(n)) for n in ns]},
                         "What best-of-N costs in KL", "N", "nats", width=460, logx=True, markers=True)),
        R.line_chart({"length of the pick": len_curve}, "Best-of-N: how long the chosen answer is", "N",
                     "tokens", width=460, logx=True, markers=True),
        R.explain(
            f"expected reward of the best of N, computed exactly from {m} scored samples per prompt over "
            f"{len(bon_prompts)} prompts (no extra sampling needed for smaller N).",
            bon_story(proxy_curve, gold_curve, len_curve)),
        R.h3("2. Rejection sampling fine-tuning"),
        R.line_chart(rs_curve, "Judge reward of ONE answer, after each round of fine-tuning", "rounds",
                     "judge reward (Skywork-1.7B)", width=600, markers=True,
                     hline=(sc_rows["start"][1] + bon8_gain, "start + best-of-8's gain") if bon8_gain is not None else None),
        R.table(["model", "proxy RM-0.6B", "judge RM-1.7B", "tokens"],
                [[n, f"{v[0]:+.2f}", f"{v[1]:+.2f}", f"{v[2]:.0f}"] for n, v in sc_rows.items()],
                caption=f"one sampled answer per prompt (temperature 0.7) on {len(eval_prompts)} held-out prompts"),
        R.table(["round", "kept", "proxy reward of the kept answers", "of all samples", "answers kept"],
                [[r, n, f"{k:+.2f}", f"{a:+.2f}", c] for r, n, k, a, c in rs_stats]),
        R.explain(
            f"each round: {args.rs_n} answers to {args.rs_prompts} new training prompts, keep one per prompt "
            "(the proxy's favourite, or a random one for the control), fine-tune for one epoch on those, repeat "
            "from the fine-tuned model.",
            "the control is the point: both lines are fine-tuned on the model's own answers, so the gap "
            "between them is what the selection alone is worth. Numbers are judge-reward changes on the same "
            f"{len(eval_prompts)} prompts, ± one standard error. " + story_rs),
        R.takeaways([
            "Best-of-N needs no training: every doubling of N buys reward, a little less each time, while its "
            "KL, log N − (N−1)/N, keeps climbing.",
            take_judge,
            take_rs,
        ]),
    ]
    return parts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
