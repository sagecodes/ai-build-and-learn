"""Policy-gradient RL for a language model, in plain torch. Chapters 6, 7, 14 and 15 all
train through `train()` here.

One RL step:
  1. rollout   - sample `group` completions for each of `prompts_per_step` prompts
  2. reward    - score each completion (a reward model, or a checker for verifiable tasks)
  3. KL        - log pi(token) - log pi_ref(token) on every token, against the frozen start
  4. advantage - how much better than expected each completion (or token) was. This is
                 the only place the algorithms differ:
                     reinforce  R - b            b = running average of past rewards
                     rloo       R - mean(others in the group)   (leave one out)
                     grpo       (R - mean(group)) / std(group)
                     ppo        GAE over per-token rewards, with a learned value model
  5. update    - the clipped surrogate, the same for all four:
                     loss = -min(ratio * A, clip(ratio, 1 - e, 1 + e) * A),
                     ratio = pi_new(token) / pi_old(token)
                 averaged over every completion token in the minibatch.

Everything is recorded per step (rewards, KL, lengths, clip fraction) for the charts, and
`snapshot()` keeps one group's tokens, advantages and log-prob changes for the
"one update, up close" visuals.
"""

from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass, field

import torch
from transformers import AutoModel

import lm

log = logging.getLogger(__name__)


# Without it, the 0.5B Instruct model's median answer to these prompts is 370 tokens and
# 40% are still going at 512, so most rollouts would be cut off mid-sentence and the reward
# model would mostly be judging truncation. With it: median 30, 90th percentile 90, all
# finish (measured on 64 UltraFeedback prompts).
BRIEF = "Keep your answers brief: a few sentences at most."


@dataclass
class Config:
    algo: str = "grpo"  # reinforce | rloo | grpo | ppo
    steps: int = 60
    prompts_per_step: int = 16
    group: int = 4
    max_new_tokens: int = 192
    temperature: float = 1.0
    lr: float = 1e-6
    critic_lr: float = 5e-6
    beta: float = 0.05  # KL penalty per nat, subtracted from the reward
    clip: float = 0.2
    minibatch: int = 16
    epochs: int = 1
    gae_lambda: float = 0.95
    reward_scale: float | None = None  # None: 1 / std of the first batch's rewards
    seed: int = 0
    snapshot_steps: tuple = (1,)
    eval_every: int = 10
    track_entropy: bool = False  # one extra forward pass per step: mean next-token entropy
    system: str | None = BRIEF  # the system prompt every rollout is sampled under


class ValueModel(torch.nn.Module):
    """PPO's critic: the same transformer body with a one-number head at every token,
    predicting the reward still to come from that point."""

    def __init__(self, name: str = lm.INSTRUCT):
        super().__init__()
        self.body = AutoModel.from_pretrained(name, dtype=torch.float32)
        self.head = torch.nn.Linear(self.body.config.hidden_size, 1)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)

    def forward(self, ids, attn):
        with torch.autocast(lm.DEVICE, dtype=torch.bfloat16):
            h = self.body(input_ids=ids, attention_mask=attn).last_hidden_state
        return self.head(h.float()).squeeze(-1)


@dataclass
class History:
    rows: list = field(default_factory=list)  # one dict per step
    snapshots: dict = field(default_factory=dict)  # step -> snapshot dict
    evals: list = field(default_factory=list)  # (step, [Sample])


def seq_advantages(algo: str, rewards: torch.Tensor, group: int, baseline: list[float]):
    """One advantage per completion. rewards: [n_prompts * group], grouped contiguously."""
    R = rewards.view(-1, group)
    if algo == "reinforce":
        b = baseline[0]
        adv = R - b
        baseline[0] = 0.9 * b + 0.1 * float(R.mean())
    elif algo == "rloo":
        adv = R - (R.sum(1, keepdim=True) - R) / (group - 1)
    elif algo == "grpo":
        adv = (R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-4)
    else:
        raise ValueError(algo)
    return adv.reshape(-1)


def gae(token_rewards, values, mask, lam: float, gamma: float = 1.0):
    """Generalized advantage estimation along each completion (right to left).
    token_rewards, values, mask: [B, L], zero outside the completion."""
    B, L = token_rewards.shape
    adv = torch.zeros_like(token_rewards)
    last = torch.zeros(B, device=token_rewards.device)
    next_v = torch.zeros(B, device=token_rewards.device)
    for t in reversed(range(L)):
        m = mask[:, t]
        delta = token_rewards[:, t] + gamma * next_v - values[:, t]
        last = delta + gamma * lam * last
        adv[:, t] = last * m
        # the step before this one bootstraps from this value; outside the completion
        # (prompt and padding) nothing carries across, and past the last token V = 0
        last = last * m
        next_v = values[:, t] * m
    return adv


def train(cfg: Config, prompts: list[str], reward_fn, eval_prompts: list[str] | None = None,
          on_step=None, policy=None, tok=None):
    """Run `cfg.steps` RL steps. reward_fn(prompts, samples) -> list[float]. Returns
    (policy, History). on_step(step, history, policy) is called after every step."""
    lm.seed_all(cfg.seed)
    rng = random.Random(cfg.seed)
    tok = tok or lm.tokenizer(lm.INSTRUCT)
    policy = policy or lm.load(lm.INSTRUCT, train=True)
    ref = lm.load(lm.INSTRUCT)
    # The trainer keeps fp32 weights (RL learning rates vanish in bf16), but sampling from
    # them under autocast re-casts every weight for every generated token: measured 3x
    # slower than a bf16 model. So rollouts come from a bf16 copy, synced each step, the
    # same split as a real RLHF system's trainer and inference engine.
    sampler = lm.load(lm.INSTRUCT)

    def sync():
        with torch.no_grad():
            for d, s_ in zip(sampler.parameters(), policy.parameters()):
                d.copy_(s_)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=0.0, betas=(0.9, 0.95))
    critic = copt = None
    if cfg.algo == "ppo":
        critic = ValueModel().to(lm.DEVICE)
        copt = torch.optim.AdamW(critic.parameters(), lr=cfg.critic_lr, weight_decay=0.0)
    hist = History()
    baseline = [0.0]
    scale = cfg.reward_scale
    t0 = time.time()
    for step in range(1, cfg.steps + 1):
        tic = {"start": time.time()}
        batch_prompts = [prompts[rng.randrange(len(prompts))] for _ in range(cfg.prompts_per_step)]
        sync()
        groups = lm.sample(sampler, tok, [lm.chat(tok, p, cfg.system) for p in batch_prompts], n=cfg.group, max_new_tokens=cfg.max_new_tokens,
                           temperature=cfg.temperature)
        flat = [s for g in groups for s in g]
        flat_prompts = [p for p, g in zip(batch_prompts, groups) for _ in g]
        tic["sample"] = time.time()
        raw = torch.tensor(reward_fn(flat_prompts, flat), dtype=torch.float32, device=lm.DEVICE)
        tic["reward"] = time.time()
        if scale is None:
            scale = 1.0 / max(float(raw.std()), 1e-3)
        if step == 1 and baseline[0] == 0.0:
            baseline[0] = float(raw.mean()) * scale
        keep = [i for i, s in enumerate(flat) if len(s.ids) > 0]
        ids, attn, cmask = lm.pad_batch([(flat[i].prompt_ids, flat[i].ids) for i in keep], tok.pad_token_id)
        with torch.no_grad():
            old_lp = lm.token_logprobs(policy, ids, attn, temperature=cfg.temperature) * cmask
            ref_lp = lm.token_logprobs(ref, ids, attn, temperature=cfg.temperature) * cmask
        tic["logprobs"] = time.time()
        kl_tok = (old_lp - ref_lp) * cmask  # k1 estimate of KL(pi || pi_ref), per token
        kl_seq = kl_tok.sum(1)
        score = raw[keep] * scale
        last_idx = (cmask * torch.arange(cmask.shape[1], device=lm.DEVICE)).argmax(1)

        if cfg.algo == "ppo":
            with torch.no_grad():
                values = critic(ids, attn) * cmask
            tok_r = -cfg.beta * kl_tok
            tok_r[torch.arange(len(keep)), last_idx] += score
            adv_tok = gae(tok_r, values, cmask, cfg.gae_lambda)
            returns = (adv_tok + values) * cmask
            m = adv_tok[cmask.bool()]
            adv_tok = ((adv_tok - m.mean()) / (m.std() + 1e-6)) * cmask  # whiten over the batch
        else:
            total = score - cfg.beta * kl_seq
            full = torch.zeros(len(flat), device=lm.DEVICE)
            full[keep] = total
            adv_seq = seq_advantages(cfg.algo, full, cfg.group, baseline)[keep]
            adv_tok = adv_seq[:, None] * cmask
            values = returns = None

        # update: shuffled minibatches, the clipped surrogate
        n = len(keep)
        clip_frac, pg_losses, v_losses = [], [], []
        for _ in range(cfg.epochs):
            perm = torch.randperm(n).tolist()
            for i in range(0, n, cfg.minibatch):
                mb = perm[i:i + cfg.minibatch]
                new_lp = lm.token_logprobs(policy, ids[mb], attn[mb], temperature=cfg.temperature)
                mk = cmask[mb]
                ratio = torch.exp((new_lp - old_lp[mb]) * mk)
                a = adv_tok[mb]
                surr = torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a)
                loss = -(surr * mk).sum() / mk.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                clip_frac.append(float((((ratio - 1).abs() > cfg.clip).float() * mk).sum() / mk.sum()))
                pg_losses.append(float(loss))
                if critic is not None:
                    v = critic(ids[mb], attn[mb])
                    vl = (((v - returns[mb]) ** 2) * mk).sum() / mk.sum()
                    vl.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    copt.step()
                    copt.zero_grad(set_to_none=True)
                    v_losses.append(float(vl))

        tic["update"] = time.time()
        lens = [len(s.ids) for s in flat]
        row = {"step": step, "reward": float(raw.mean()), "reward_std": float(raw.std()),
               "kl": float(kl_seq.mean()), "len": sum(lens) / len(lens),
               "finished": sum(s.finished for s in flat) / len(flat), "clip": sum(clip_frac) / len(clip_frac),
               "loss": sum(pg_losses) / len(pg_losses), "time": time.time() - t0,
               "zero_adv_groups": float(((raw.view(-1, cfg.group).std(1)) < 1e-6).float().mean()),
               "secs": {k: round(tic[k] - tic[p], 2) for p, k in zip(list(tic), list(tic)[1:])}}
        if v_losses:
            row["value_loss"] = sum(v_losses) / len(v_losses)
        if cfg.track_entropy:
            ent = lm.token_entropy(policy, ids, attn)
            row["entropy"] = float((ent * cmask).sum() / cmask.sum())
        hist.rows.append(row)

        if step in cfg.snapshot_steps:
            with torch.no_grad():
                g0 = list(range(cfg.group))  # the first prompt's group
                g0 = [keep.index(i) for i in g0 if i in keep]
                after = lm.token_logprobs(policy, ids[g0], attn[g0], temperature=cfg.temperature)
            snap = {"prompt": batch_prompts[0], "samples": [], "algo": cfg.algo}
            for j, b in enumerate(g0):
                L = int(attn[b].sum())
                p_len = int((cmask[b] == 0)[:L].sum())
                toks = lm.decode_tokens(tok, ids[b, p_len:L].tolist())
                snap["samples"].append({
                    "text": flat[keep[b]].text, "tokens": toks, "reward": float(raw[keep[b]]),
                    "adv": adv_tok[b, p_len:L].tolist(),
                    "dlogp": (after[j, p_len:L] - old_lp[b, p_len:L]).tolist(),
                    "old_lp": old_lp[b, p_len:L].tolist(),
                    "kl": kl_tok[b, p_len:L].tolist(),
                    "values": (values[b, p_len:L] / scale).tolist() if values is not None else None,
                })
            snap["group_rewards"] = [s["reward"] for s in snap["samples"]]
            hist.snapshots[step] = snap

        if eval_prompts and (step % cfg.eval_every == 0 or step == 1):
            sync()
            ev = lm.sample(sampler, tok, [lm.chat(tok, p, cfg.system) for p in eval_prompts], n=1, max_new_tokens=cfg.max_new_tokens, temperature=0)
            hist.evals.append((step, [g[0] for g in ev]))

        log.info("  %s step %d/%d  reward %+.2f  kl %.2f  len %.0f  clip %.3f  (%.0fs; %s)", cfg.algo, step, cfg.steps,
                 row["reward"], row["kl"], row["len"], row["clip"], row["time"],
                 " ".join(f"{k} {v:.1f}s" for k, v in row["secs"].items()))
        if on_step:
            on_step(step, hist, policy)
    del ref, critic, sampler
    lm.guard()
    return policy, hist


def best_of(rows, key, last_frac=1 / 3):
    """Mean of a metric over the last third of training (less noisy than the final step)."""
    k = max(1, int(len(rows) * last_frac))
    xs = [r[key] for r in rows[-k:]]
    return sum(xs) / len(xs)


def smooth(points, w: int = 5):
    out = []
    for i in range(len(points)):
        lo = max(0, i - w + 1)
        ys = [p[1] for p in points[lo:i + 1]]
        out.append((points[i][0], sum(ys) / len(ys)))
    return out


def sd(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1))
