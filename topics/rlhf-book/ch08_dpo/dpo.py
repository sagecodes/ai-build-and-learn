"""Chapter 8: direct preference optimization (DPO).

DPO skips the reward model and the RL loop. It trains the policy straight on preference
pairs with one loss:

    loss = -log sigmoid( beta * [ (log pi(chosen) - log ref(chosen))
                                 - (log pi(rejected) - log ref(rejected)) ] )

The bracket is a reward in disguise: beta * log(pi / ref) is the reward the policy
"implies" for an answer. So DPO is still learning a reward model, just one stored in the
policy's own probabilities.

Three experiments, all from Qwen2.5-0.5B-Instruct:
  1. offline DPO on UltraFeedback pairs, watching chosen and rejected log-probs
  2. the beta dial: how far DPO is allowed to move from the reference
  3. offline vs online: the same number of pairs, either fixed (UltraFeedback, written by
     other models) or sampled from the policy itself and labelled by a reward model.
Answers are judged by a different, bigger reward model than the one that labels pairs.

    python -m ch08_dpo.dpo                     # about 2 hours
    python -m ch08_dpo.dpo --parts offline
"""

from __future__ import annotations

import argparse
import logging
import random
import time

import torch
import torch.nn.functional as F

import lm
import report as R
import rl
from ch05_reward_model.rm import load_pairs

log = logging.getLogger(__name__)

JUDGE_RM = "Skywork/Skywork-Reward-V2-Qwen3-1.7B"  # judges; the 0.6B one labels online pairs


def prompt_ids(tok, prompt: str) -> list[int]:
    return tok(lm.chat(tok, prompt), add_special_tokens=False).input_ids


def response_ids(tok, response: str) -> list[int]:
    return tok(response + "<|im_end|>", add_special_tokens=False).input_ids


@torch.no_grad()
def seq_logps(model, tok, triples, batch: int = 8):
    """Summed log-prob of each completion: triples = [(prompt_ids, completion_ids)]."""
    out = []
    for i in range(0, len(triples), batch):
        ids, attn, cmask = lm.pad_batch(triples[i:i + batch], tok.pad_token_id)
        out += (lm.token_logprobs(model, ids, attn) * cmask).sum(1).tolist()
    return out


def dpo_train(policy, ref, tok, pairs, beta: float, lr: float = 1e-6, batch: int = 16, micro: int = 4,
              checkpoints=(), on_checkpoint=None):
    """pairs: [{p, c, r}] token ids. Reference log-probs are computed once, up front."""
    ref_c = seq_logps(ref, tok, [(x["p"], x["c"]) for x in pairs])
    ref_r = seq_logps(ref, tok, [(x["p"], x["r"]) for x in pairs])
    batch = min(batch, len(pairs))  # online rounds can yield fewer pairs than one batch
    steps = max(1, len(pairs) // batch)
    order = list(range(len(pairs)))
    random.Random(0).shuffle(order)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lm.cosine_lr(s, steps, warmup=max(1, steps // 10)))
    hist = []
    if on_checkpoint and 0 in checkpoints:
        on_checkpoint(0, hist)
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = order[(step - 1) * batch: step * batch]
        tot = acc = 0.0
        for m in range(0, batch, micro):
            sub = idx[m:m + micro]
            if not sub:
                continue
            seqs = [(pairs[i]["p"], pairs[i]["c"]) for i in sub] + [(pairs[i]["p"], pairs[i]["r"]) for i in sub]
            ids, attn, cmask = lm.pad_batch(seqs, tok.pad_token_id)
            lp = (lm.token_logprobs(policy, ids, attn) * cmask).sum(1)
            lc, lr_ = lp[:len(sub)], lp[len(sub):]
            rc = beta * (lc - torch.tensor([ref_c[i] for i in sub], device=lm.DEVICE))
            rr = beta * (lr_ - torch.tensor([ref_r[i] for i in sub], device=lm.DEVICE))
            loss = -F.logsigmoid(rc - rr).sum() / batch
            loss.backward()
            tot += float(loss)
            acc += float((rc > rr).sum())
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        hist.append({"step": step, "loss": tot, "acc": acc / batch})
        if step % 25 == 0:
            log.info("  DPO beta=%g step %d/%d loss %.3f acc %.2f (%.1fs/step)", beta, step, steps, tot,
                     acc / batch, (time.time() - t0) / step)
        if on_checkpoint and step in checkpoints:
            on_checkpoint(step, hist)
    return hist


def generate(policy, tok, prompts, max_new=400, temperature=0.7, seed=0, n=1):
    lm.seed_all(seed)
    out = lm.sample(policy, tok, [lm.chat(tok, p) for p in prompts], n=n, max_new_tokens=max_new,
                    temperature=temperature)
    return out if n > 1 else [g[0] for g in out]


@torch.no_grad()
def kl_to_ref(policy, ref, tok, samples):
    """Average summed log(pi/ref) over the policy's own answers: a sample estimate of KL."""
    trip = [(s.prompt_ids, s.ids) for s in samples if s.ids]
    a = seq_logps(policy, tok, trip)
    b = seq_logps(ref, tok, trip)
    return sum(x - y for x, y in zip(a, b)) / len(trip)


@torch.no_grad()
def implicit_reward_strip(policy, ref, tok, p_ids, c_ids, beta, label) -> str:
    ids, attn, cmask = lm.pad_batch([(p_ids, c_ids)], tok.pad_token_id)
    d = (lm.token_logprobs(policy, ids, attn) - lm.token_logprobs(ref, ids, attn))[0, len(p_ids):].tolist()
    r = [beta * x for x in d]
    toks = lm.decode_tokens(tok, c_ids)
    vmax = max(1e-6, sorted(abs(x) for x in r)[int(0.97 * (len(r) - 1))])
    return R.tokens(toks, r, vmax=vmax, label=f"{label}: implicit reward β·log(π/π_ref) summed = {sum(r):+.2f}",
                    tips=[f"β·log(π/π_ref) = {x:+.3f}" for x in r]), r


def credit_story(credits: list[float]) -> str:
    """How concentrated the per-token implicit reward is, measured on the two strips."""
    mags = sorted((abs(x) for x in credits), reverse=True)
    total = sum(mags) or 1.0
    top = max(1, len(mags) // 10)
    share = sum(mags[:top]) / total
    out = ["DPO's 'reward model' has per-token credit for free, because it is a sum of per-token log-ratios."]
    if share > 0.3:
        out.append(f"The credit is far from uniform: the top 10% of tokens carry {share:.0%} of it (an even "
                   "spread would be 10%).")
    else:
        out.append(f"Here it is spread fairly evenly: the top 10% of tokens carry {share:.0%} of it.")
    return " ".join(out)


def beta_story(s0, dial) -> str:
    """Section 2's 'what to notice', from the dial's measured rows [(beta, scored), ...]."""
    dial = sorted(dial)
    out = ["β is DPO's version of chapter 6's KL penalty: the same coefficient, in the same place in the derivation."]
    kls = [d["kl"] for _, d in dial]
    if all(a > b for a, b in zip(kls, kls[1:])):
        out.append(f"Lower β moves the policy further: KL {kls[-1]:.1f} at β = {dial[-1][0]:g} up to {kls[0]:.1f} "
                   f"at β = {dial[0][0]:g}.")
    rw = [d["reward"] for _, d in dial]
    se = max(d["se"] for _, d in dial)
    spread = rw[0] - rw[-1]
    if all(a > b for a, b in zip(rw, rw[1:])) and spread < 2 * se * 2 ** 0.5:
        out.append(f"The judge reward drifts up as β falls ({rw[-1]:+.2f} → {rw[0]:+.2f}, from {s0['reward']:+.2f} "
                   f"at the start), but each number is ±{se:.2f}, so the whole spread is inside the noise: this "
                   "run cannot tell the β values apart on quality, only on how far they moved.")
    elif all(a > b for a, b in zip(rw, rw[1:])):
        out.append(f"Here every step down in β also bought judge reward ({rw[-1]:+.2f} → {rw[0]:+.2f}, from "
                   f"{s0['reward']:+.2f} at the start; each number is ±{se:.2f}). Push β lower still and the "
                   "policy is free to drift wherever the data's quirks point, which is chapter 14's story.")
    elif max(rw) - min(rw) < 2 * se * 2 ** 0.5:
        out.append(f"On quality the β values cannot be told apart: judge rewards {min(rw):+.2f} to {max(rw):+.2f} "
                   f"(start {s0['reward']:+.2f}), each ±{se:.2f}. What β measurably controls here is how far the "
                   "policy moves.")
    else:
        best = max(dial, key=lambda t: t[1]["reward"])
        out.append(f"The best judge reward comes at β = {best[0]:g} ({best[1]['reward']:+.2f}, ±{se:.2f}): more "
                   "movement stops paying past that point.")
    lens = [d["len"] for _, d in dial]
    if max(lens) - min(lens) < 0.1 * s0["len"]:
        out.append(f"Length barely changes with β ({min(lens):.0f} to {max(lens):.0f} tokens): what the policy "
                   "learned from these pairs is not just 'write more'.")
    return " ".join(out)


def online_story(s0, on_pts, off_pts, so, sf) -> tuple[str, str]:
    """Section 3's 'what to notice' and its takeaway, from the measured online and offline curves."""
    se = (so["se"] ** 2 + sf["se"] ** 2) ** 0.5
    gap = so["reward"] - sf["reward"]
    out = []
    if gap > 2 * se:
        out.append(f"After {on_pts[-1][0]:,} pairs, online DPO is clearly ahead ({so['reward']:+.2f} vs "
                   f"{sf['reward']:+.2f}, a gap of {gap:.2f} against noise of ±{se:.2f}).")
    else:
        lead = "online is ahead on the point estimate" if gap > 0 else "offline is ahead on the point estimate"
        out.append(f"After {on_pts[-1][0]:,} pairs the two are within noise ({so['reward']:+.2f} vs "
                   f"{sf['reward']:+.2f}, ±{se:.2f}): {lead}, but one run this size cannot settle it.")
    if len(on_pts) > 2 and on_pts[1][1] - s0["reward"] < se and on_pts[-1][1] - on_pts[1][1] > se:
        out.append(f"The first round alone did nothing ({on_pts[1][1]:+.2f}); the gain came in the second. One "
                   "reading: round-two pairs are sampled from the already-updated policy, so they point at its "
                   "current mistakes.")
    out.append(f"The matched offline run moved the judge by {off_pts[-1][1] - s0['reward']:+.2f}: its pairs are "
               "about answers other, bigger models wrote, not the ones this policy gives.")
    if gap > 2 * se and so["len"] < sf["len"] - 10:
        out.append(f"Online answers also got shorter ({so['len']:.0f} vs {sf['len']:.0f} tokens), so the gain is not "
                   "length.")
    if gap > 2 * se:
        out.append("One caveat: the labeller (Skywork 0.6B) and the judge (Skywork 1.7B) come from the same family "
                   "and may share blind spots. This is the gap the chapter describes between offline DAAs and "
                   "on-policy methods, and why most current recipes generate preference data from the policy itself.")
        take = ("Pairs sampled from the policy itself taught more per pair than fixed pairs from other models: the "
                "offline/online gap is the reason recipes now generate preference data on-policy.")
    else:
        out.append("Showing the on-policy advantage the chapter describes cleanly would take more pairs or more "
                   "seeds than this run has.")
        take = ("The book argues on-policy pairs teach more per pair than fixed pairs from other models; at this "
                "scale online and offline DPO ended within noise of each other.")
    return " ".join(out), take


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="offline,beta,online")
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--betas", default="0.01,0.5", help="extra betas for the dial (plus --beta)")
    ap.add_argument("--dial-pairs", type=int, default=1600)
    ap.add_argument("--online-pairs", type=int, default=800)
    ap.add_argument("--online-rounds", type=int, default=2)
    ap.add_argument("--eval", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-6)
    args = ap.parse_args(argv)
    on = set(args.parts.split(","))
    lm.guard()
    title = "<h2>Chapter 8: Direct preference optimization (DPO)</h2>"
    R.set_live_title(title)
    tok = lm.tokenizer(lm.INSTRUCT)
    tok_fn = lambda p, r: prompt_ids(tok, p) + response_ids(tok, r)  # noqa: E731
    raw = load_pairs("train", args.train + args.online_pairs * args.online_rounds + 200, tok_fn, max_len=768)
    held_raw = load_pairs("test", 200, tok_fn, max_len=768)

    def ids_of(x):
        return {"p": prompt_ids(tok, x["prompt"]), "c": response_ids(tok, x["chosen"]),
                "r": response_ids(tok, x["rejected"])}

    train = [ids_of(x) for x in raw[:args.train]]
    held = [ids_of(x) for x in held_raw]
    eval_prompts = [x["prompt"] for x in held_raw[:args.eval]]
    ref = lm.load(lm.INSTRUCT)
    results = {}  # name -> generations
    parts = [title, R.intro(
        "<b>What this is.</b> Chapters 5 and 6 built RLHF in two stages: fit a reward model to preference "
        "pairs, then run RL against it. <b>DPO</b> does it in one: it trains the policy directly on the "
        "pairs, with a loss that makes the chosen answer more likely <i>relative to a frozen reference "
        "copy</i> and the rejected one less likely. The trick is that <code>β·log(π(y)/π_ref(y))</code> "
        "behaves exactly like a reward: DPO is fitting a Bradley–Terry reward model whose rewards are read "
        "off the policy's own probabilities. No sampling, no reward model, no critic: just supervised "
        "learning on pairs.")]

    start_gens = generate(ref, tok, eval_prompts)
    results["start (Qwen2.5-0.5B-Instruct)"] = (start_gens, 0.0)

    if "offline" in on:
        policy = lm.load(lm.INSTRUCT, train=True)
        held_ref_c = seq_logps(ref, tok, [(x["p"], x["c"]) for x in held])
        held_ref_r = seq_logps(ref, tok, [(x["p"], x["r"]) for x in held])
        steps = args.train // 16
        ckpts = sorted({0, 10, 25, 50, 100, steps // 2, steps})
        curve = {"chosen": [], "rejected": [], "margin": [], "acc": []}

        def on_ckpt(step, hist):
            c = seq_logps(policy, tok, [(x["p"], x["c"]) for x in held])
            r = seq_logps(policy, tok, [(x["p"], x["r"]) for x in held])
            dc = [a - b for a, b in zip(c, held_ref_c)]
            dr = [a - b for a, b in zip(r, held_ref_r)]
            curve["chosen"].append((step, sum(dc) / len(dc)))
            curve["rejected"].append((step, sum(dr) / len(dr)))
            curve["margin"].append((step, args.beta * sum(a - b for a, b in zip(dc, dr)) / len(dc)))
            curve["acc"].append((step, 100 * sum(a > b for a, b in zip(dc, dr)) / len(dc)))
            print(f"  step {step}: held-out log-prob change chosen {curve['chosen'][-1][1]:+.1f}, rejected "
                  f"{curve['rejected'][-1][1]:+.1f}, implicit-reward accuracy {curve['acc'][-1][1]:.0f}%")
            R.live(R.progress(f"Offline DPO, step {step} of {steps}", step / steps), logp_charts(curve))

        print(f"Offline DPO: {len(train)} UltraFeedback pairs, beta {args.beta}")
        hist = dpo_train(policy, ref, tok, train, args.beta, lr=args.lr, checkpoints=ckpts, on_checkpoint=on_ckpt)
        gens = generate(policy, tok, eval_prompts)
        results[f"offline DPO, β = {args.beta:g}, {len(train):,} pairs"] = (gens, kl_to_ref(policy, ref, tok, gens))
        ex = min(held_raw[:60], key=lambda t: abs(len(t["chosen"]) - 500) + abs(len(t["rejected"]) - 500))
        exi = ids_of(ex)
        (s_c, r_c) = implicit_reward_strip(policy, ref, tok, exi["p"], exi["c"], args.beta, "Chosen answer")
        (s_r, r_r) = implicit_reward_strip(policy, ref, tok, exi["p"], exi["r"], args.beta, "Rejected answer")
        strips = R.row(s_c, s_r)
        del policy
        lm.guard()
        parts += [
            R.h3("1. What DPO does to the two answers"),
            logp_charts(curve),
            R.explain(
                f"{len(held)} held-out pairs. Left: the average change in log-probability (summed over the "
                "answer's tokens) of the chosen and the rejected answer, relative to the reference model. "
                "Right: how often the policy's implicit reward ranks the pair correctly, and the average "
                "implicit-reward margin.",
                "the loss only cares about the <i>gap</i>. It is happy to make the chosen answer less likely, "
                "as long as the rejected one falls faster. Read the left chart's two lines against each "
                "other: this is the 'likelihood displacement' the chapter warns about, where probability "
                "leaves both answers in the data and goes somewhere else."),
            strips,
            R.scale_legend("less likely than the reference", "more likely"),
            R.explain("one held-out pair after training. Each token is shaded by its share of the implicit "
                      "reward, β·log(π/π_ref): how much more (blue) or less (red) likely the trained policy "
                      "makes it than the reference did. Hover for the number.",
                      credit_story(r_c + r_r)),
        ]

    if "beta" in on:
        betas = [args.beta] + [float(b) for b in args.betas.split(",") if b]
        dial_rows = []
        for b in sorted(set(betas)):
            key = f"offline DPO, β = {b:g}, {args.dial_pairs:,} pairs"
            print(f"Beta dial: beta {b}")
            R.live(R.progress(f"β dial: β = {b:g}", 0.5))
            policy = lm.load(lm.INSTRUCT, train=True)
            dpo_train(policy, ref, tok, train[:args.dial_pairs], b, lr=args.lr)
            gens = generate(policy, tok, eval_prompts)
            results[key] = (gens, kl_to_ref(policy, ref, tok, gens))
            dial_rows.append((b, key))
            del policy
            lm.guard()
        results["_dial"] = dial_rows

    if "online" in on:
        labeler = lm.RewardModel()
        policy = lm.load(lm.INSTRUCT, train=True)
        pool = raw[args.train:]
        off_policy = lm.load(lm.INSTRUCT, train=True)
        total = 0
        online_curve, offline_curve = [], []
        for rnd in range(args.online_rounds):
            prompts = [x["prompt"] for x in pool[rnd * args.online_pairs:(rnd + 1) * args.online_pairs]]
            print(f"Online DPO round {rnd + 1}: sampling 2 answers to {len(prompts)} prompts from the policy")
            R.live(R.progress(f"Online DPO round {rnd + 1} of {args.online_rounds}: sampling", rnd / args.online_rounds))
            two = generate(policy, tok, prompts, n=2, temperature=1.0, seed=rnd)
            pr = [p for p in prompts for _ in range(2)]
            sc = labeler.score(pr, [s.text for g in two for s in g])
            pairs = []
            for i, g in enumerate(two):
                a, b = sc[2 * i], sc[2 * i + 1]
                if abs(a - b) < 0.5 or not g[0].ids or not g[1].ids:
                    continue  # too close to call: skip, as most online pipelines do
                win, lose = (g[0], g[1]) if a > b else (g[1], g[0])
                pairs.append({"p": win.prompt_ids, "c": win.ids, "r": lose.ids})
            print(f"  {len(pairs)} labelled pairs")
            dpo_train(policy, ref, tok, pairs, args.beta, lr=args.lr)
            # the offline control: the same number of fixed UltraFeedback pairs
            off = [ids_of(x) for x in pool[rnd * args.online_pairs:rnd * args.online_pairs + len(pairs)]]
            dpo_train(off_policy, ref, tok, off, args.beta, lr=args.lr)
            total += len(pairs)
            g_on = generate(policy, tok, eval_prompts)
            g_off = generate(off_policy, tok, eval_prompts)
            results[f"online DPO after {total} pairs"] = (g_on, kl_to_ref(policy, ref, tok, g_on))
            results[f"offline DPO after {total} pairs"] = (g_off, kl_to_ref(off_policy, ref, tok, g_off))
            online_curve.append(total)
        results["_online"] = online_curve
        del policy, off_policy, labeler
        lm.guard()

    # Judge everything with the bigger reward model (it never labelled any training pair).
    del ref
    lm.guard()
    judge = lm.RewardModel(JUDGE_RM)
    scored = {}
    for name, val in results.items():
        if name.startswith("_"):
            continue
        gens, kl = val
        sc = judge.score(eval_prompts, [g.text for g in gens])
        scored[name] = {"reward": sum(sc) / len(sc), "se": rl.sd(sc) / len(sc) ** 0.5,
                        "len": sum(len(g.ids) for g in gens) / len(gens),
                        "kl": kl, "finished": sum(g.finished for g in gens) / len(gens), "gens": gens}
        print(f"  {name:45s} judge {scored[name]['reward']:+.2f}  len {scored[name]['len']:.0f}  KL {kl:.1f}")
    del judge
    lm.guard()
    start_name = "start (Qwen2.5-0.5B-Instruct)"
    s0 = scored[start_name]

    if "_dial" in results:
        rows = [[start_name, "", f"{s0['reward']:+.2f}", "0", f"{s0['len']:.0f}"]]
        for b, key in results["_dial"]:
            s = scored[key]
            rows.append([f"β = {b:g}", "stronger leash" if b >= 0.5 else ("weak leash" if b <= 0.02 else ""),
                         f"{s['reward']:+.2f}", f"{s['kl']:.1f}", f"{s['len']:.0f}"])
        parts += [
            R.h3("2. The β dial"),
            R.table(["model", "", "judge reward", "KL from reference (nats/answer)", "tokens"], rows,
                    caption=f"each trained on the same {args.dial_pairs:,} pairs; {len(eval_prompts)} held-out prompts"),
            R.explain(
                "β sets how much a given change in log-probability counts as reward. A small β means the loss "
                "needs big log-ratio gaps before it is satisfied, so the policy moves further from the "
                "reference. KL here is measured on the policy's own sampled answers.",
                beta_story(s0, [(b, scored[key]) for b, key in results["_dial"]])),
        ]
    take_online = ("The book argues pairs sampled from the policy itself teach more per pair than fixed pairs "
                   "from other models, which is why recipes now generate preference data on-policy.")
    if "_online" in results:
        on_pts = [(n, scored[f"online DPO after {n} pairs"]["reward"]) for n in results["_online"]]
        off_pts = [(n, scored[f"offline DPO after {n} pairs"]["reward"]) for n in results["_online"]]
        on_pts, off_pts = [(0, s0["reward"])] + on_pts, [(0, s0["reward"])] + off_pts
        last = results["_online"][-1]
        so, sf = scored[f"online DPO after {last} pairs"], scored[f"offline DPO after {last} pairs"]
        story_online, take_online = online_story(s0, on_pts, off_pts, so, sf)
        parts += [
            R.h3("3. Offline vs online preference data"),
            R.line_chart({"online (own answers, labelled by RM-0.6B)": on_pts,
                          "offline (UltraFeedback answers)": off_pts},
                         "Judge reward (Skywork-Reward-V2-1.7B) vs pairs trained on", "preference pairs",
                         "judge reward", width=640, markers=True),
            R.table(["", "judge reward", "KL", "tokens"],
                    [["online", f"{so['reward']:+.2f}", f"{so['kl']:.1f}", f"{so['len']:.0f}"],
                     ["offline", f"{sf['reward']:+.2f}", f"{sf['kl']:.1f}", f"{sf['len']:.0f}"]]),
            R.explain(
                "online: every round the policy writes two answers to each prompt, a small reward model picks "
                "the better one, and DPO trains on those pairs. Offline: the same number of UltraFeedback "
                "pairs, written by other (mostly much bigger) models. A different, bigger reward model judges "
                "both, so the online run cannot win just by fooling its own labeller.",
                story_online),
        ]

    names = [n for n in scored]
    cards = [R.chat_card(eval_prompts[2], scored[n]["gens"][2].text, title=n, width=520,
                         meta=f"judge reward on this answer set: {scored[n]['reward']:+.2f} · "
                              f"{len(scored[n]['gens'][2].ids)} tokens") for n in names]
    parts += [
        R.h3("4. What the answers look like"),
        R.slider(cards, names, "One held-out prompt, answered by each model", interval_ms=2500),
        R.takeaways([
            "DPO is a reward model in disguise: β·log(π/π_ref) is the reward, and the loss is Bradley–Terry.",
            "It only sees the gap. Both answers' probabilities can fall while the loss improves; the probability "
            "goes somewhere the data never showed.",
            "β plays the role of the KL penalty: smaller β, further from the reference.",
            take_online,
        ]),
    ]
    return parts


def logp_charts(curve) -> str:
    return R.row(
        R.line_chart({"chosen answer": curve["chosen"], "rejected answer": curve["rejected"]},
                     "Held-out log-prob change vs the reference", "DPO step", "Δ log π (nats, summed per answer)",
                     width=520, colors={"chosen answer": R.BLUE, "rejected answer": R.RED}, hline=(0, "reference")),
        R.line_chart({"implicit reward ranks the pair right": curve["acc"]}, "Held-out preference accuracy",
                     "DPO step", "% of pairs", width=480, ylim=(40, 100), hline=(50, "coin flip")),
        R.line_chart({"implicit reward margin": curve["margin"]}, "β·(Δchosen − Δrejected)", "DPO step",
                     "reward margin", width=420),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
