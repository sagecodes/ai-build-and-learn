"""Chapter 6: reinforcement learning against a reward model.

The policy (Qwen2.5-0.5B-Instruct) answers prompts; a reward model (Skywork-Reward-V2,
0.6B) scores each answer; policy-gradient RL makes high-scoring answers more likely,
with a KL penalty that keeps it close to where it started. Four algorithms, one shared
loop (rl.py), differing only in the advantage: how much better than expected each answer
(or each token) was.

    reinforce  R - b                  b = running average reward
    rloo       R - mean(the other answers to the same prompt)
    grpo       (R - mean(group)) / std(group)
    ppo        per-token, from a learned value model (GAE)

    python -m ch06_policy_gradient.pg                       # 4 algorithms, about 80 minutes
    python -m ch06_policy_gradient.pg --algos grpo,ppo --steps 30
"""

from __future__ import annotations

import argparse
import math
import logging
import random

import lm
import report as R
import rl

log = logging.getLogger(__name__)

EVAL_PROMPTS = [
    "What is the capital of Australia?",
    "Give me three tips for sleeping better.",
    "Write a haiku about a cat watching rain.",
]
NAMES = {"reinforce": "REINFORCE (+ running baseline)", "rloo": "RLOO (leave-one-out)",
         "grpo": "GRPO (group-normalized)", "ppo": "PPO (learned value + GAE)"}
COLORS = {"reinforce": R.MUTED, "rloo": R.ORANGE, "grpo": R.BLUE, "ppo": R.AQUA}


def load_prompts(n: int, seed: int = 0, max_chars: int = 300) -> list[str]:
    """Short single-turn prompts from UltraFeedback, minus code requests (the 0.6B reward
    model and a 192-token budget are both poor judges of code)."""
    from datasets import load_dataset
    rows = load_dataset("trl-lib/ultrafeedback_binarized", split="train")
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    out, seen = [], set()
    for i in idx:
        p = rows[i]["chosen"][0]["content"].strip()
        low = p.lower()
        if len(p) > max_chars or p in seen or any(w in low for w in ("code", "python", "sql", "function",
                                                                       "javascript", "c++", "java ", "html")):
            continue
        seen.add(p)
        out.append(p)
        if len(out) >= n:
            break
    return out


def reward_fn_for(rm: lm.RewardModel):
    def fn(prompts, samples):
        return rm.score(prompts, [s.text for s in samples])
    return fn


# ── report pieces ───────────────────────────────────────────────────────────────

def advantage_table(rewards: list[float]) -> str:
    """What each sequence-level estimator would hand the SAME four answers."""
    import torch
    r = torch.tensor(rewards)
    mean = float(r.mean())
    rows = []
    rloo = [(x - (r.sum() - x) / (len(r) - 1)) for x in r]
    grpo = (r - r.mean()) / (r.std() + 1e-4)
    for i, x in enumerate(rewards):
        rows.append([f"answer {i + 1}", f"{x:+.2f}", f"{x - mean:+.2f}", f"{float(rloo[i]):+.2f}", f"{float(grpo[i]):+.2f}"])
    return R.table(["", "reward", "REINFORCE: R − mean of the four", "RLOO: R − mean(others)",
                    "GRPO: (R − mean) / std"], rows,
                   caption="The textbook formulas applied to the same four answers. The real runs below also "
                           "rescale rewards, and REINFORCE's baseline is a running average over earlier batches, "
                           "so their numbers differ; the ranking is what carries over")


def update_story(snaps: dict) -> str:
    """Section 1's 'what to notice', from every run's first-step snapshot: did each token move
    the way its advantage said, and do confident tokens move less?"""
    agree = total = 0
    sure, unsure = [], []
    for snap in snaps.values():
        for smp in snap["samples"]:
            for a, d, lp in zip(smp["adv"], smp["dlogp"], smp.get("old_lp") or [None] * len(smp["adv"])):
                if abs(a) < 0.05 or d == 0:
                    continue
                total += 1
                agree += (a > 0) == (d > 0)
                if lp is not None:
                    (sure if math.exp(lp) > 0.9 else unsure if math.exp(lp) < 0.5 else []).append(abs(d))
    out = ["for REINFORCE, RLOO and GRPO every token in an answer gets the same advantage: the whole answer is "
           "praised or blamed as one. PPO's critic gives each token its own."]
    if total:
        share = agree / total
        out.append(f"Yet only {share:.0%} of tokens actually moved the way their own advantage said.")
        if share < 0.75:
            out.append("One step updates weights shared by all 64 answers at once, so what happens to a token "
                       "is mostly the side effect of every other answer's push on the same weights. Only the "
                       "average over many steps follows the advantage; any single token's story is noisy.")
    if sure and unsure:
        ms, mu = sum(sure) / len(sure), sum(unsure) / len(unsure)
        if mu > 1.5 * ms:
            out.append(f"Tokens the model was already sure of (p &gt; 0.9) moved {ms:.3f} nats on average, tokens "
                       f"where it had a real choice (p &lt; 0.5) moved {mu:.3f}: the gradient of log p is small "
                       "where p is near 1, so the update lands on the choices.")
        else:
            out.append(f"Confident tokens (p &gt; 0.9) moved {ms:.3f} nats on average and uncertain ones (p &lt; 0.5) "
                       f"{mu:.3f}: here confidence did not protect a token from moving.")
    return " ".join(out)


def training_story(runs: dict, finals: dict) -> str:
    """Section 2's 'what to notice', from the measured curves."""
    out = []
    eff = {a: (f["reward"] - runs[a].rows[0]["reward"]) / max(f["kl"], 1e-3) for a, f in finals.items()}
    gain = {a: f["reward"] - runs[a].rows[0]["reward"] for a, f in finals.items()}
    best = max(finals, key=lambda a: finals[a]["reward"])
    out.append(f"{NAMES[best]} ends highest ({finals[best]['reward']:+.2f}, from {runs[best].rows[0]['reward']:+.2f}).")
    thrifty = max(eff, key=eff.get)
    costly = min(eff, key=eff.get)
    if thrifty != costly and min(gain.values()) > 0 and min(f["kl"] for f in finals.values()) > 0.5:
        out.append(f"Reward per nat of KL is the fairer comparison: {NAMES[thrifty]} gains "
                   f"{eff[thrifty]:.2f} reward per nat, {NAMES[costly]} {eff[costly]:.2f}.")
    if "reinforce" in finals and "rloo" in finals and finals["reinforce"]["kl"] > 1.5 * finals["rloo"]["kl"]:
        out.append(f"REINFORCE drifts {finals['reinforce']['kl']:.1f} nats against RLOO's "
                   f"{finals['rloo']['kl']:.1f}: a baseline averaged over unrelated prompts lets easy prompts "
                   "look like good answers, so much of its movement is not about answer quality.")
    if "ppo" in gain and len(gain) > 1:
        others = [g for a, g in gain.items() if a != "ppo"]
        if sum(others) > 0 and gain["ppo"] < 0.5 * (sum(others) / len(others)):
            vl = [r["value_loss"] for r in runs["ppo"].rows if "value_loss" in r]
            vtxt = (f" (its value loss goes from {vl[0]:.2f} to {sum(vl[-10:]) / len(vl[-10:]):.2f})" if len(vl) > 10
                    else "")
            out.append(f"PPO gains least ({gain['ppo']:+.2f}). Its critic starts from nothing{vtxt}, and until it "
                       f"predicts well its per-token advantages are mostly noise; in {len(runs['ppo'].rows)} steps it never "
                       "catches up. "
                       "That is the price of per-token credit, and why GRPO and RLOO, which need no critic, took "
                       "over for language models.")
    l0 = sum(sum(r["len"] for r in h.rows[:5]) / 5 for h in runs.values()) / len(runs)
    l1 = sum(f["len"] for f in finals.values()) / len(finals)
    if l1 > 1.2 * l0:
        out.append(f"Length grows, from {l0:.0f} to {l1:.0f} tokens: this reward model likes longer answers "
                   "(chapter 5) and RL finds that out quickly.")
    else:
        out.append(f"Length does not grow ({l0:.0f} tokens in the first steps, {l1:.0f} at the end), even though "
                   "this reward model scores longer answers higher (chapter 5), probably because the system prompt "
                   "asks for brief answers and the KL penalty charges for leaving that habit. Chapter 14 removes the leash.")
    return " ".join(out)


def snapshot_view(snap, show_values: bool) -> str:
    out = [f'<div class="u" style="margin:6px 0">👤 {R.esc(snap["prompt"])}</div>']
    for i, s in enumerate(snap["samples"]):
        adv = s["adv"]
        lbl = (f"answer {i + 1}: reward {s['reward']:+.2f} · "
               + (f"advantage per token, from {min(adv):+.2f} to {max(adv):+.2f}" if snap["algo"] == "ppo"
                  else f"advantage {adv[0]:+.2f} on every token"))
        out.append(R.tokens(s["tokens"], adv, vmax=2.0, label=lbl,
                            tips=[f"advantage {a:+.2f}, log-prob change after the update {d:+.3f}"
                                  for a, d in zip(adv, s["dlogp"])]))
        dl = s["dlogp"]
        vmax = max(1e-6, sorted(abs(x) for x in dl)[int(0.95 * (len(dl) - 1))])
        out.append(R.tokens(s["tokens"], dl, vmax=vmax,
                            label=f"↳ after the update: how much more (blue) or less (red) likely each token became",
                            tips=[f"log π_new − log π_old = {d:+.3f}" for d in dl]))
        if show_values and s["values"] is not None:
            v = s["values"]
            out.append(R.tokens(s["tokens"], v, vmax=max(1e-6, max(abs(x) for x in v)), pos=R.AQUA,
                                label="↳ the critic's value V(token): the reward it expects from here on "
                                      "(in reward units)", tips=[f"V = {x:+.2f}" for x in v]))
    return "".join(out)


def reel(hist: rl.History, prompts) -> tuple[list[str], list[str]]:
    frames, caps = [], []
    for step, samples in hist.evals:
        frames.append(R.row(*[R.chat_card(p, s.text, width=420, meta=f"{len(s.ids)} tokens")
                              for p, s in zip(prompts, samples)]))
        caps.append(f"after {step} RL steps (greedy answers)")
    return frames, caps


def curves(runs: dict, key: str, w: int = 5):
    return {NAMES[a]: rl.smooth([(r["step"], r[key]) for r in h.rows], w) for a, h in runs.items()}


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--algos", default="reinforce,rloo,grpo,ppo")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--prompts-per-step", type=int, default=16)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-6)
    args = ap.parse_args(argv)
    lm.guard()
    algos = [a for a in args.algos.split(",") if a]
    title = "<h2>Chapter 6: Reinforcement learning (policy gradients)</h2>"
    R.set_live_title(title)
    prompts = load_prompts(2000)
    rm = lm.RewardModel()
    reward_fn = reward_fn_for(rm)
    runs: dict[str, rl.History] = {}
    finals = {}

    for k, algo in enumerate(algos):
        cfg = rl.Config(algo=algo, steps=args.steps, prompts_per_step=args.prompts_per_step, group=args.group,
                        max_new_tokens=args.max_new, beta=args.beta, lr=args.lr,
                        snapshot_steps=(1, args.steps), eval_every=max(1, args.steps // 6))
        print(f"{NAMES[algo]}: {cfg.steps} steps x {cfg.prompts_per_step} prompts x {cfg.group} answers")

        def on_step(step, hist, _policy, algo=algo, k=k):
            if step % 5 and step != cfg.steps:
                return
            live = {**runs, algo: hist}
            R.live(R.progress(f"{NAMES[algo]} ({k + 1} of {len(algos)}), step {step} of {cfg.steps}",
                              (k + step / cfg.steps) / len(algos)),
                   R.row(R.line_chart(curves(live, "reward"), "Reward-model score of its answers", "RL step",
                                      "reward (mean of 64)", width=560, colors={NAMES[a]: COLORS[a] for a in live}),
                         R.line_chart(curves(live, "kl"), "KL from the starting model", "RL step",
                                      "nats per answer", width=560, colors={NAMES[a]: COLORS[a] for a in live})))

        policy, hist = rl.train(cfg, prompts, reward_fn, eval_prompts=EVAL_PROMPTS, on_step=on_step)
        runs[algo] = hist
        finals[algo] = {key: rl.best_of(hist.rows, key) for key in ("reward", "kl", "len", "clip", "finished")}
        print(f"  {algo}: last-third reward {finals[algo]['reward']:+.2f}, KL {finals[algo]['kl']:.2f}, "
              f"length {finals[algo]['len']:.0f}")
        del policy
        lm.guard()

    start = {a: h.rows[0] for a, h in runs.items()}
    col = {NAMES[a]: COLORS[a] for a in runs}
    ref_algo = "grpo" if "grpo" in runs else algos[0]
    first = runs[ref_algo].snapshots[1]
    snap_frames = [snapshot_view(runs[a].snapshots[1], a == "ppo") for a in runs]
    snap_caps = [f"{NAMES[a]}, its own first RL step" for a in runs]
    best = max(finals, key=lambda a: finals[a]["reward"])
    reel_frames, reel_caps = reel(runs[best], EVAL_PROMPTS)
    late_frames = [snapshot_view(runs[a].snapshots[args.steps], a == "ppo") for a in runs]

    table_rows = [[NAMES[a], f"{start[a]['reward']:+.2f}", f"{f['reward']:+.2f}", f"{f['kl']:.1f}",
                   f"{f['len']:.0f}", f"{f['finished']:.0%}", f"{f['clip']:.1%}"] for a, f in finals.items()]

    parts = [
        title,
        R.intro(
            "<b>What this is.</b> The model writes answers; a <b>reward model</b> (chapter 5) scores them; RL "
            "makes the high-scoring answers more likely. One step: 16 prompts, 4 answers each, score all 64, "
            "then nudge every token's probability up or down by its <b>advantage</b>: how much better than "
            "expected its answer turned out. A <b>KL penalty</b> (β = "
            f"{args.beta}) charges the model for every nat it drifts from where it started, so it improves "
            "answers without forgetting how to write.<br><br>"
            "The four algorithms here share everything (sampler, optimizer, clipped update) except the "
            "advantage. REINFORCE compares to a running average; RLOO compares each answer to the other "
            "three answers to the <i>same prompt</i>; GRPO does the same and divides by the spread; PPO "
            "trains a second network, a <b>critic</b>, to predict the reward from every token onward, and "
            "gives each token its own advantage."),
        R.h3("1. One update, up close"),
        advantage_table(first["group_rewards"]),
        R.explain(
            "four answers to one prompt, scored by the reward model, and the number each sequence-level "
            "estimator multiplies into every token of that answer.",
            "they agree on the ranking; they differ in the baseline and the scale. A prompt where every "
            "answer is good gets small RLOO/GRPO advantages even though the rewards are high: the model only "
            "learns from <i>differences</i> between its own attempts."),
        R.slider(snap_frames, snap_caps, "Each algorithm's first update, token by token", interval_ms=4000),
        R.scale_legend("pushed down", "pushed up"),
        R.explain(
            "each answer is drawn twice. First its advantage per token (what the update was told), then how "
            "much each token's log-probability actually moved after the step (hover any token for both numbers).",
            update_story({a: runs[a].snapshots[1] for a in runs})),
        R.h3("2. Training"),
        R.row(R.line_chart(curves(runs, "reward"), "Reward-model score", "RL step", "reward (mean of 64 answers)",
                           width=560, colors=col),
              R.line_chart(curves(runs, "kl"), "KL from the starting model", "RL step", "nats per answer",
                           width=560, colors=col)),
        R.row(R.line_chart(curves(runs, "len"), "Answer length", "RL step", "tokens", width=560, colors=col),
              R.line_chart(curves(runs, "clip"), "Tokens whose ratio got clipped", "RL step", "fraction",
                           width=560, colors=col)),
        R.table(["algorithm", "reward at step 1", "reward, last third", "KL, last third", "tokens",
                 "finished", "clipped"], table_rows,
                caption="One seed each; 'last third' averages the final third of training to smooth the noise"),
        R.explain(
            "reward and length are smoothed over 5 steps. KL is measured on the training answers "
            "(sum over tokens of log π − log π_ref).",
            training_story(runs, finals)),
        R.h3("3. After training"),
        R.slider(late_frames, [f"{NAMES[a]}, its last RL step" for a in runs],
                 "The last update of each run", interval_ms=4000),
        R.slider(reel_frames, reel_caps, f"The same prompts, as {NAMES[best]} trains", interval_ms=1500),
        R.explain("greedy answers to three fixed prompts at checkpoints of the highest-scoring run.",
                  "compare the first and the last frame: the style shifts towards what this reward model likes."),
        R.takeaways([
            "Policy-gradient RLHF is 'make good answers more likely', weighted by an advantage: reward minus "
            "what was expected.",
            "RLOO and GRPO get their baseline for free from the other answers to the same prompt; PPO pays "
            "for a whole second network to get per-token credit.",
            "With one reward at the end of each answer, every token-level story is an estimate: the "
            "credit-assignment problem never goes away.",
            "Reward climbs with KL. The KL penalty is what keeps the policy from wandering off to wherever "
            "the reward model is easiest to please.",
        ]),
    ]
    del rm
    lm.guard()
    return parts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
