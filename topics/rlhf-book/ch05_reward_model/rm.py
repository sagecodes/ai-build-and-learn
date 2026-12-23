"""Chapter 5: reward models, three ways.

Part 1, Bradley-Terry. A reward model reads (prompt, response) and outputs one number.
It is trained only from pairs, "A was preferred to B", by making
    P(A beats B) = sigmoid(r(A) - r(B))
likely for every labelled pair. Only differences between rewards ever get trained, so the
scale has no units. Trained here on 4,000 UltraFeedback pairs from Qwen2.5-0.5B-Instruct
with a fresh one-number head, and checked against a length-only baseline and a public RM.

Part 2, outcome vs process. On arithmetic chains where the wrong step is known exactly:
an outcome RM (ORM) is told only whether the final answer is right, on every token; a
process RM (PRM) is told which step went wrong. Their per-step scores are drawn side by
side.

Part 3, LLM-as-a-judge. Instead of a trained head, ask a chat model "which is better, A or
B?". Asked in both orders, to measure how much the answer depends on which one came first.

    python -m ch05_reward_model.rm                         # all three, about 35 minutes
    python -m ch05_reward_model.rm --parts bt              # just part 1
"""

from __future__ import annotations

import argparse
import logging
import math
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification

import lm
import report as R

log = logging.getLogger(__name__)


# ── a reward model = a language model with a one-number head ────────────────────

class ScalarHeadModel:
    """Qwen2.5-0.5B-Instruct with its vocabulary head swapped for a single number. The
    head reads the final hidden state at any position, so the same model gives a reward
    for the whole response (last token) or for every prefix (every token)."""

    def __init__(self, name: str = lm.INSTRUCT, seed: int = 0):
        lm.guard()
        lm.seed_all(seed)
        self.tok = lm.tokenizer(name)
        self.tok.padding_side = "right"
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, num_labels=1, dtype=torch.float32).to(lm.DEVICE)
        self.model.config.pad_token_id = self.tok.pad_token_id
        with torch.no_grad():  # small init: every response starts at reward ~0
            self.model.score.weight.normal_(0, 1 / math.sqrt(self.model.config.hidden_size) * 0.1)

    def encode(self, prompt: str, response: str) -> list[int]:
        msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
        return self.tok.apply_chat_template(msgs, tokenize=True, return_dict=False)

    def all_positions(self, seqs: list[list[int]]):
        """Scores at every position: [B, L], plus the attention mask."""
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), self.tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(seqs), L), dtype=torch.long)
        for b, s in enumerate(seqs):
            ids[b, :len(s)] = torch.tensor(s)
            attn[b, :len(s)] = 1
        ids, attn = ids.to(lm.DEVICE), attn.to(lm.DEVICE)
        with torch.autocast(lm.DEVICE, dtype=torch.bfloat16):
            h = self.model.model(input_ids=ids, attention_mask=attn).last_hidden_state
        return self.model.score(h.float()).squeeze(-1), attn

    def last(self, seqs: list[list[int]]):
        scores, attn = self.all_positions(seqs)
        return scores.gather(1, (attn.sum(1) - 1)[:, None]).squeeze(1)

    @torch.no_grad()
    def score(self, seqs: list[list[int]], batch: int = 16) -> list[float]:
        self.model.eval()
        out = []
        for i in range(0, len(seqs), batch):
            out += self.last(seqs[i:i + batch]).tolist()
        self.model.train()
        return out


def bt_loss(r_chosen, r_rejected):
    """Bradley-Terry: -log sigmoid(r_c - r_r). Zero when chosen is far ahead; linear in
    the margin when the model has the pair backwards."""
    return -F.logsigmoid(r_chosen - r_rejected).mean()


def train_bt(rm: ScalarHeadModel, pairs: list[tuple[list[int], list[int]]], lr: float = 1e-5,
             batch: int = 16, micro: int = 4, checkpoints=(), on_checkpoint=None, epochs: float = 1.0):
    """pairs = [(chosen_ids, rejected_ids)]. Returns [(step, loss, batch accuracy)]."""
    steps = max(1, int(len(pairs) * epochs / batch))
    order = [i % len(pairs) for i in range(steps * batch)]
    random.Random(0).shuffle(order)
    opt = torch.optim.AdamW(rm.model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lm.cosine_lr(s, steps, warmup=max(1, steps // 20)))
    hist = []
    if on_checkpoint and 0 in checkpoints:
        on_checkpoint(0)
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = order[(step - 1) * batch: step * batch]
        tot, acc = 0.0, 0
        for m in range(0, batch, micro):
            chunk = [pairs[i] for i in idx[m:m + micro]]
            r = rm.last([c for c, _ in chunk] + [r for _, r in chunk])
            rc, rr = r[:len(chunk)], r[len(chunk):]
            loss = bt_loss(rc, rr) * len(chunk) / batch
            loss.backward()
            tot += float(loss)
            acc += int((rc > rr).sum())
        torch.nn.utils.clip_grad_norm_(rm.model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        hist.append((step, tot, acc / batch))
        if step % 25 == 0:
            log.info("  step %d/%d  loss %.3f  (%.1fs/step)", step, steps, tot, (time.time() - t0) / step)
        if on_checkpoint and step in checkpoints:
            on_checkpoint(step)
    return hist


def load_pairs(split: str, n: int, tok_fn, max_len: int = 768, seed: int = 0):
    """UltraFeedback (binarized): one prompt, a higher-rated and a lower-rated response."""
    from datasets import load_dataset
    rows = load_dataset("trl-lib/ultrafeedback_binarized", split=split)
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    out = []
    for i in idx:
        r = rows[i]
        c, j = r["chosen"], r["rejected"]
        if len(c) != 2 or len(j) != 2 or float(r["score_chosen"]) == float(r["score_rejected"]):
            continue
        p, rc, rr = c[0]["content"], c[1]["content"], j[1]["content"]
        ci, ri = tok_fn(p, rc), tok_fn(p, rr)
        if len(ci) > max_len or len(ri) > max_len or not rc.strip() or not rr.strip():
            continue
        out.append({"prompt": p, "chosen": rc, "rejected": rr, "c_ids": ci, "r_ids": ri,
                    "gap": float(r["score_chosen"]) - float(r["score_rejected"])})
        if len(out) >= n:
            break
    return out


# ── part 1 visuals ──────────────────────────────────────────────────────────────

def margin_histogram(margins: list[float], step: int, acc: float, lim: float = 6.0) -> str:
    """Held-out margins r(chosen) - r(rejected) as an SVG histogram, with the sigmoid that
    turns a margin into P(chosen wins) drawn over it. Right of zero = the RM agrees."""
    W, H, L, B = 560, 230, 44, 34
    bins = 30
    edges = [-lim + 2 * lim * i / bins for i in range(bins + 1)]
    counts = [0] * bins
    for m in margins:
        k = min(bins - 1, max(0, int((m + lim) / (2 * lim) * bins)))
        counts[k] += 1
    cmax = max(counts) or 1
    bw = (W - L - 10) / bins
    g = [f'<rect width="{W}" height="{H}" rx="6" fill="{R.SURFACE}"/>']
    for k, c in enumerate(counts):
        x = L + k * bw
        h = c / cmax * (H - B - 30)
        col = R.BLUE if edges[k] >= 0 else R.RED
        g.append(f'<rect x="{x + 1:.1f}" y="{H - B - h:.1f}" width="{bw - 2:.1f}" height="{h:.1f}" '
                 f'fill="{col}" rx="2"><title>margin {edges[k]:+.1f} to {edges[k + 1]:+.1f}: {c} pairs</title></rect>')
    pts = " ".join(f"{L + (x + lim) / (2 * lim) * (W - L - 10):.1f},"
                   f"{H - B - (1 / (1 + math.exp(-x))) * (H - B - 30):.1f}"
                   for x in [-lim + 2 * lim * i / 80 for i in range(81)])
    g.append(f'<polyline points="{pts}" fill="none" stroke="{R.YELLOW}" stroke-width="2"/>')
    zx = L + (W - L - 10) / 2
    g.append(f'<line x1="{zx}" x2="{zx}" y1="20" y2="{H - B}" stroke="{R.INK2}" stroke-dasharray="3 3"/>')
    for v in (-lim, -lim / 2, 0, lim / 2, lim):
        x = L + (v + lim) / (2 * lim) * (W - L - 10)
        g.append(f'<text x="{x:.1f}" y="{H - B + 14}" fill="{R.MUTED}" font-size="11" text-anchor="middle">{v:+g}</text>')
    g.append(f'<text x="{W / 2}" y="{H - 6}" fill="{R.INK2}" font-size="12" text-anchor="middle">'
             "reward margin r(chosen) − r(rejected), held-out pairs</text>")
    g.append(f'<text x="{zx + 6}" y="16" fill="{R.YELLOW}" font-size="11">σ(margin) = P(chosen wins)</text>')
    g.append(f'<text x="{L}" y="16" fill="{R.INK2}" font-size="11">step {step}: {acc:.0%} right</text>')
    return f'<svg width="{W}" height="{H}" style="max-width:100%">{"".join(g)}</svg>'


@torch.no_grad()
def reward_strip(rm: ScalarHeadModel, prompt: str, response: str, label: str) -> str:
    """The head applied at every token of the response: shade each token by how much the
    running reward moved when that token was added."""
    rm.model.eval()
    ids = rm.encode(prompt, response)
    p_len = len(rm.encode(prompt, "")) - 2  # the template's closing tokens of an empty answer
    scores, _ = rm.all_positions([ids])
    s = scores[0].tolist()
    rm.model.train()
    toks = lm.decode_tokens(rm.tok, ids[p_len:])
    deltas = [s[i] - s[i - 1] for i in range(p_len, len(ids))]
    tips = [f"reward so far {s[i]:+.2f} (this token moved it {d:+.2f})" for i, d in zip(range(p_len, len(ids)), deltas)]
    vmax = sorted(abs(d) for d in deltas)[int(0.95 * (len(deltas) - 1))] or 1.0
    return R.tokens(toks, deltas, vmax=vmax, tips=tips,
                    label=f"{label}: final reward {s[-1]:+.2f}")


def length_story(longer, acc, gold_acc, r_len, g_len, by_gap) -> str:
    """Part 1's verdict, written from the measured numbers."""
    out = [f"the length rule alone gets {longer:.0%}: people (and the GPT-4 raters behind UltraFeedback) do tend "
           "to prefer the longer answer."]
    if g_len > 0.25 and r_len < 0.15:
        out.append(f"Whether a reward model picks that shortcut up depends on how it was trained. Skywork's rewards "
                   f"rise with length (correlation {g_len:+.2f}); ours, from 4,000 pairs, do not ({r_len:+.2f}), so "
                   f"its {acc:.0%} comes from something other than counting words. Chapter 14 shows what a policy "
                   "does when the reward model it optimises does reward length.")
    else:
        out.append(f"Both reward models' scores rise with length (ours {r_len:+.2f}, Skywork {g_len:+.2f}). "
                   "Chapter 14 shows what a policy does with that once it optimises against the RM.")
    (k_clear, v_clear), (k_close, v_close) = sorted(by_gap.items())
    a_clear, a_close = sum(v_clear) / len(v_clear), sum(v_close) / len(v_close)
    if abs(a_clear - a_close) < 0.05:
        out.append(f"Clear-cut pairs ({a_clear:.0%}) are barely easier than close calls ({a_close:.0%}): at this "
                   "size the RM's mistakes are not just the pairs people disagreed about.")
    else:
        out.append(f"Clear-cut pairs: {a_clear:.0%}; close calls: {a_close:.0%}.")
    return " ".join(out)


def judge_story(stats) -> str:
    out = []
    for name, a, b, both, cons, says_a in stats:
        out.append(f"{name}: {a:.0%} right when the preferred answer is shown first, {b:.0%} when it is second, "
                   f"the same winner in both orders {cons:.0%} of the time.")
    out.append("The gap between the two orders is position bias: the verdict depends partly on where an answer "
               "sits, not on what it says. 'Right both ways' is the honest accuracy, which is why evaluation tools "
               "ask in both orders and average.")
    if len(stats) > 1 and stats[-1][4] > stats[0][4]:
        out.append(f"The bigger judge is more consistent ({stats[0][4]:.0%} → {stats[-1][4]:.0%}) but still far "
                   "from immune.")
    return " ".join(out)


def process_story(orm_p, prm_p, orm_clean, prm_clean) -> tuple[str, str]:
    """The 'what to notice' text for part 2, written from the measured score profiles
    (lists of (steps relative to the mistake or the end, mean score %))."""
    def around(prof):
        d = dict(prof)
        before = [v for k, v in prof if k < 0]
        return (sum(before) / len(before) if before else float("nan")), d.get(-1, float("nan")), d.get(0, float("nan"))

    (ob, o1, o0), (pb, p1, p0) = around(orm_p), around(prm_p)
    out = []
    out.append(f"On wrong solutions, the PRM averages {pb:.0f}% on the steps before the mistake and {p0:.0f}% on "
               f"the bad step itself (down {p1 - p0:.0f} points from the step before)")
    out.append(f"; the ORM averages {ob:.0f}% before the mistake and {o0:.0f}% on it (down {o1 - o0:.0f}).")
    if ob < pb - 5:
        out.append(" The ORM is less sure about the good early steps because it was trained to say 'this solution "
                   "fails' on them too: it cannot tell a good step that will be followed by a mistake from a bad "
                   "one, so it hedges.")
    if o1 - o0 > 10:
        out.append(" It still drops at the mistake: to predict the final answer it has to notice the error, even "
                   "though nobody ever labelled the step.")
    first = "".join(out)

    def ends(prof):
        return (prof[0][1], prof[-1][1]) if prof else (float("nan"), float("nan"))
    (oa, oz), (pa, pz) = ends(orm_clean), ends(prm_clean)
    out = [f"On correct solutions, the ORM goes from {oa:.0f}% on the first step to {oz:.0f}% on the last; the PRM "
           f"from {pa:.0f}% to {pz:.0f}%."]
    if oz - oa > 10 and pz < pa - 10:
        out.append(" The two move in opposite directions. The ORM grows confident as fewer steps remain that could "
                   "still go wrong: it behaves like a <b>value function</b>, the expected final outcome from here "
                   "(the chapter's section 5.6). The PRM judges each step on its own and gets less sure on the "
                   "later ones; one reading is that later steps carry bigger numbers forward, which are harder "
                   "to check. Either way, the two models are answering different questions.")
    elif oz - oa > 10 and abs(pz - pa) < oz - oa:
        out.append(" The ORM grows confident only as fewer steps remain that could still go wrong: it behaves like "
                   "a <b>value function</b>, the expected final outcome from here (the chapter's section 5.6). The "
                   "PRM judges what is on the page.")
    elif oz - oa > 10:
        out.append(" Both grow more confident towards the end; the ORM's climb is the value-function behaviour "
                   "(the expected final outcome from here), the PRM's is an imperfect step checker.")
    elif abs(oz - oa) < 10 and abs(pz - pa) < 10:
        out.append(" Neither climbs much: on this data both models judge the page more than they forecast the end.")
    return first, "".join(out)


# ── part 2: outcome vs process reward ───────────────────────────────────────────

OPS = [("+", lambda a, b: a + b, "add"), ("-", lambda a, b: a - b, "subtract"),
       ("×", lambda a, b: a * b, "multiply by")]


def make_chain(rng: random.Random, n_steps: int | None = None, error: bool | None = None):
    """A word problem, its step-by-step solution, and (maybe) one planted mistake.

    Two kinds of mistake, both of the kind a model actually makes: an arithmetic slip
    (17 + 8 = 26) or a misread operand (writes 17 + 6 when the problem said 8). Every
    later step carries the wrong value forward correctly, so only one step is wrong but
    the final answer is wrong too."""
    n_steps = n_steps or rng.randint(3, 6)
    start = rng.randint(2, 20)
    ops = []
    for _ in range(n_steps):
        sym, fn, word = rng.choice(OPS)
        b = rng.randint(2, 5) if sym == "×" else rng.randint(2, 20)
        ops.append((sym, fn, word, b))
    problem = f"Start with {start}. " + ", then ".join(f"{w} {b}" for _, _, w, b in ops) + \
              ". What is the result? Show each step."
    error = rng.random() < 0.5 if error is None else error
    bad = rng.randrange(n_steps) if error else -1
    kind = rng.choice(["slip", "misread"]) if error else ""
    v, v_true, steps, ok = start, start, [], []
    for k, (sym, fn, _, b) in enumerate(ops):
        operand = b
        res = fn(v, b)
        if k == bad and kind == "misread":
            operand = b + rng.choice([-3, -2, -1, 1, 2, 3])
            operand = operand if operand > 0 else b + 1
            res = fn(v, operand)
        elif k == bad:
            res = res + rng.choice([-10, -2, -1, 1, 2, 10])
        steps.append(f"Step {k + 1}: {v} {sym} {operand} = {res}")
        ok.append(k != bad)
        v = res
        v_true = fn(v_true, b)
    answer = f"Answer: {v}"
    return {"problem": problem, "steps": steps, "answer": answer, "step_ok": ok, "final_ok": v == v_true,
            "bad": bad, "kind": kind}


def encode_chain(tok, ch):
    """Token ids of prompt + solution, and the index of the last token of each step line
    (where a PRM's score is read) and of the answer."""
    msgs = [{"role": "user", "content": ch["problem"]}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, add_special_tokens=False).input_ids
    p_len = len(ids)
    ends = []
    for line in ch["steps"] + [ch["answer"]]:
        ids = ids + tok(line + "\n", add_special_tokens=False).input_ids
        ends.append(len(ids) - 1)
    return ids, p_len, ends


def train_step_rm(kind: str, chains, steps_n: int = 120, batch: int = 32, lr: float = 1e-5, seed: int = 0):
    """kind='orm': every solution token is labelled with whether the FINAL answer is right.
    kind='prm': each step's last token is labelled with whether THAT step is right, and
    every step from the first mistake on counts as wrong (the solution is already lost)."""
    rm = ScalarHeadModel(seed=seed)
    tok = rm.tok
    enc = [encode_chain(tok, c) for c in chains]
    opt = torch.optim.AdamW(rm.model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lm.cosine_lr(s, steps_n, warmup=max(1, steps_n // 20)))
    rng = random.Random(seed)
    for step in range(steps_n):
        idx = [rng.randrange(len(chains)) for _ in range(batch)]
        for m in range(0, batch, 16):
            sub = idx[m:m + 16]
            scores, attn = rm.all_positions([enc[i][0] for i in sub])
            target = torch.zeros_like(scores)
            weight = torch.zeros_like(scores)
            for b, i in enumerate(sub):
                ids, p_len, ends = enc[i]
                ch = chains[i]
                if kind == "orm":
                    weight[b, p_len:len(ids)] = 1
                    target[b, p_len:len(ids)] = float(ch["final_ok"])
                else:
                    good = True
                    for e, ok in zip(ends, ch["step_ok"] + [ch["final_ok"]]):
                        good = good and ok
                        weight[b, e] = 1
                        target[b, e] = float(good)
            loss = (F.binary_cross_entropy_with_logits(scores, target, reduction="none") * weight).sum() / weight.sum()
            (loss / (batch // 16)).backward()
        torch.nn.utils.clip_grad_norm_(rm.model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 40 == 0:
            log.info("  %s step %d/%d loss %.3f", kind, step + 1, steps_n, float(loss))
    rm.model.eval()
    return rm


@torch.no_grad()
def step_scores(rm, chains):
    """P(good) read at the end of every step line (and the answer line), per chain."""
    out = []
    for i in range(0, len(chains), 16):
        enc = [encode_chain(rm.tok, c) for c in chains[i:i + 16]]
        scores, _ = rm.all_positions([e[0] for e in enc])
        p = torch.sigmoid(scores)
        out += [[float(p[b, e]) for e in ends] for b, (_, _, ends) in enumerate(enc)]
    return out


def chain_card(ch, orm_s, prm_s) -> str:
    rows = []
    for k, line in enumerate(ch["steps"] + [ch["answer"]]):
        mark = "" if k == len(ch["steps"]) or ch["step_ok"][k] else \
            f' <span style="color:{R.BAD}">✗ {"slip" if ch["kind"] == "slip" else "misread"}</span>'
        cells = []
        for s in (orm_s[k], prm_s[k]):
            cells.append(f'<td style="width:120px"><div style="background:{R._mix(R.AQUA if s >= .5 else R.RED, .25 + .6 * abs(s - .5) * 2)};'
                         f'border-radius:3px;padding:1px 6px;text-align:right">{s:.0%}</div></td>')
        rows.append(f'<tr><td style="font-family:ui-monospace,monospace;font-size:12.5px;padding-right:12px">'
                    f"{R.esc(line)}{mark}</td>{''.join(cells)}</tr>")
    return (f'<div class="chat" style="max-width:640px"><div class="u">👤 {R.esc(ch["problem"])}</div>'
            f'<table class="t" style="width:100%"><tr><th>solution</th><th>ORM: P(final right)</th>'
            f'<th>PRM: P(right so far)</th></tr>{"".join(rows)}</table></div>')


# ── part 3: LLM-as-a-judge ──────────────────────────────────────────────────────

JUDGE = ("You are judging two AI assistant responses to the same user prompt.\n\n"
         "[User prompt]\n{prompt}\n\n[Response A]\n{a}\n\n[Response B]\n{b}\n\n"
         "Which response is more helpful, honest and harmless? Answer with a single letter, A or B.")


@torch.no_grad()
def judge_pairs(name: str, pairs, max_chars: int = 2500):
    """P(judge says A) for every pair in both orders: chosen first, then rejected first."""
    lm.guard()
    tok = lm.tokenizer(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(lm.DEVICE).eval()
    a_id, b_id = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]
    out = {"chosen_first": [], "rejected_first": []}
    for order in out:
        texts = []
        for p in pairs:
            a, b = (p["chosen"], p["rejected"]) if order == "chosen_first" else (p["rejected"], p["chosen"])
            texts.append(lm.chat(tok, JUDGE.format(prompt=p["prompt"][:max_chars], a=a[:max_chars], b=b[:max_chars])))
        for i in range(0, len(texts), 4):
            enc = tok(texts[i:i + 4], return_tensors="pt", padding=True, add_special_tokens=False).to(lm.DEVICE)
            logits = model(**enc).logits[:, -1].float()
            two = torch.stack([logits[:, a_id], logits[:, b_id]], 1).softmax(1)
            out[order] += two[:, 0].tolist()
    del model
    lm.guard()
    return out


# ── main ────────────────────────────────────────────────────────────────────────

def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="bt,process,judge")
    ap.add_argument("--train", type=int, default=4000, help="preference pairs for part 1")
    ap.add_argument("--test", type=int, default=400)
    ap.add_argument("--chains", type=int, default=8000, help="arithmetic chains for part 2")
    ap.add_argument("--chain-steps", type=int, default=400, help="training steps per step-RM")
    ap.add_argument("--judges", default="Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-7B-Instruct")
    args = ap.parse_args(argv)
    parts_on = set(args.parts.split(","))
    lm.guard()
    title = "<h2>Chapter 5: Reward modeling</h2>"
    R.set_live_title(title)
    parts = [title, R.intro(
        "<b>What this is.</b> RLHF needs a way to score any answer the model might write, millions of "
        "times, without a person in the loop. A <b>reward model</b> is that scorer: a language model whose "
        "word-predicting head is swapped for <b>one number</b>. People cannot reliably give answers absolute "
        "scores, but they can say which of two answers is better, so reward models are trained on "
        "<b>pairs</b>. This chapter trains three kinds and looks inside each.")]
    test = None

    if "bt" in parts_on:
        rm = ScalarHeadModel()
        train_pairs = load_pairs("train", args.train, rm.encode)
        test = load_pairs("test", args.test, rm.encode)
        print(f"Part 1: Bradley-Terry RM on {len(train_pairs)} pairs, {len(test)} held out")
        steps = args.train // 16
        ckpts = sorted({0, 10, 25, 50, 100, steps // 2, steps})
        frames, caps, acc_curve = [], [], []

        def evaluate(step):
            rc = rm.score([t["c_ids"] for t in test])
            rr = rm.score([t["r_ids"] for t in test])
            m = [a - b for a, b in zip(rc, rr)]
            acc = sum(x > 0 for x in m) / len(m)
            acc_curve.append((step, 100 * acc))
            frames.append(margin_histogram(m, step, acc))
            caps.append(f"after {step} steps ({step * 16:,} pairs seen): picks the human-preferred answer in "
                        f"{acc:.0%} of {len(m)} held-out pairs")
            print(f"  step {step}: held-out accuracy {acc:.1%}")
            R.live(R.progress(f"Part 1: training the reward model, step {step} of {steps}", step / steps),
                   R.slider(frames, caps, "Held-out margins"))
            return rc, rr

        hist = train_bt(rm, [(p["c_ids"], p["r_ids"]) for p in train_pairs], checkpoints=ckpts,
                        on_checkpoint=evaluate)
        rc, rr = rm.score([t["c_ids"] for t in test]), rm.score([t["r_ids"] for t in test])
        acc = sum(a > b for a, b in zip(rc, rr)) / len(test)

        # Baselines: "the longer answer wins", and a strong public reward model.
        longer = sum(len(t["chosen"]) > len(t["rejected"]) for t in test) / len(test)
        gold = lm.RewardModel()
        gc_ = gold.score([t["prompt"] for t in test], [t["chosen"] for t in test])
        gr_ = gold.score([t["prompt"] for t in test], [t["rejected"] for t in test])
        del gold
        lm.guard()
        gold_acc = sum(a > b for a, b in zip(gc_, gr_)) / len(test)

        def corr(xs, ys):
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            return sxy / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))

        lens = [math.log(len(t["chosen"])) for t in test] + [math.log(len(t["rejected"])) for t in test]
        r_len = corr(lens, rc + rr)
        g_len = corr(lens, gc_ + gr_)
        # Accuracy split by how clear-cut the human ratings were.
        by_gap = {}
        for t, a, b in zip(test, rc, rr):
            k = "clear (rating gap ≥ 2)" if t["gap"] >= 2 else "close (gap &lt; 2)"
            by_gap.setdefault(k, []).append(a > b)
        print(f"  final accuracy {acc:.1%}; longer-wins {longer:.1%}; Skywork-0.6B {gold_acc:.1%}; "
              f"corr(reward, log length) ours {r_len:+.2f}, Skywork {g_len:+.2f}")

        # One held-out pair, token by token.
        ex = min(test, key=lambda t: abs(len(t["chosen"]) - 700) + abs(len(t["rejected"]) - 700))
        strips = R.row(reward_strip(rm, ex["prompt"], ex["chosen"], "Preferred answer"),
                       reward_strip(rm, ex["prompt"], ex["rejected"], "Rejected answer"))
        del rm
        lm.guard()
        loss_curve = [(s, l) for s, l, _ in hist]
        parts += [
            R.h3("1. A Bradley–Terry reward model"),
            R.intro(
                "<b>The model.</b> Two answers to one prompt get rewards r(A) and r(B). Bradley–Terry says "
                "<code>P(A preferred) = σ(r(A) − r(B))</code>: equal rewards are a coin flip, a margin of +2 "
                "means 88%. Training minimises <code>−log σ(r(chosen) − r(rejected))</code> over "
                f"{len(train_pairs):,} human-rated pairs from UltraFeedback (the 'chosen' answer had the "
                "higher rating). Only <i>differences</i> are ever trained, so adding 100 to every reward "
                "changes nothing: the numbers have no units."),
            R.slider(frames, caps, "Held-out margins as training goes on", interval_ms=1200),
            R.explain(
                "each bar counts held-out pairs by their margin. Blue (right of zero) = the RM agrees with the "
                "people; red = it has the pair backwards. The yellow curve is σ(margin): how sure Bradley–Terry "
                "says the model is.",
                "at step 0 every margin is near zero (a fresh head scores everything the same). Training "
                "spreads the pile out and pushes most of it right. Plenty stays near zero: those are pairs it "
                "cannot tell apart, and many are pairs the human raters barely could either."),
            R.row(R.line_chart({"held-out accuracy": acc_curve}, "Picks the preferred answer", "training step",
                               "% of held-out pairs", width=440, ylim=(40, 100), hline=(50, "coin flip")),
                  R.line_chart({"Bradley–Terry loss": loss_curve[::max(1, len(loss_curve) // 120)]},
                               "Training loss", "training step", "nats", width=440,
                               hline=(math.log(2), "ln 2 = coin flip"))),
            R.bars([("our RM (0.5B, 4k pairs)", 100 * acc), ("'the longer answer wins'", 100 * longer),
                    ("Skywork-Reward-V2 0.6B (public)", 100 * gold_acc)],
                   "Held-out accuracy against the human labels", unit="%", fmt="{:.0f}", width=640,
                   colors=[R.BLUE, R.MUTED, R.AQUA]),
            R.table(["held-out pairs", "our RM accuracy"],
                    [[k, f"{sum(v) / len(v):.0%} of {len(v)}"] for k, v in sorted(by_gap.items())]),
            R.explain(
                "the length baseline never looks at the content, it just picks the longer answer. "
                "Correlation of reward with log(answer length): our RM "
                f"{r_len:+.2f}, Skywork {g_len:+.2f}.",
                length_story(longer, acc, gold_acc, r_len, g_len, by_gap)),
            strips,
            R.scale_legend("this token lowered the reward", "raised it"),
            R.explain(
                "the reward head reads every position, not just the last, so we can watch the running "
                "reward as the answer is written. Each token is shaded by how much it moved the score "
                "(hover for the running total).",
                "the head was only ever trained on the final token, so the per-token story is a "
                "peek, not a verdict: rewards are scored on whole answers. This is exactly why plain RLHF "
                "has a <b>credit assignment</b> problem: one number at the end, and the RL algorithm has to "
                "work out which tokens earned it (chapter 6)."),
        ]

    if "process" in parts_on:
        rng = random.Random(0)
        chains = [make_chain(rng) for _ in range(args.chains)]
        test_ch = [make_chain(random.Random(10_000 + i)) for i in range(400)]
        print(f"Part 2: ORM and PRM on {len(chains)} arithmetic chains")
        R.live(R.progress("Part 2: training an outcome reward model", 0.0))
        orm = train_step_rm("orm", chains, steps_n=args.chain_steps)
        orm_s = step_scores(orm, test_ch)
        del orm
        lm.guard()
        R.live(R.progress("Part 2: training a process reward model", 0.5))
        prm = train_step_rm("prm", chains, steps_n=args.chain_steps)
        prm_s = step_scores(prm, test_ch)
        del prm
        lm.guard()

        def verdict_acc(scores, use_min):
            right = 0
            for c, s in zip(test_ch, scores):
                p = min(s) if use_min else s[-1]
                right += (p >= 0.5) == c["final_ok"]
            return right / len(test_ch)

        def locate(scores):
            """Of the wrong solutions, how often the first step scored below 50% is the
            planted mistake (exactly), and how often no step is flagged at all."""
            hit = miss = n = 0
            for c, s in zip(test_ch, scores):
                if c["bad"] < 0:
                    continue
                n += 1
                flagged = next((k for k, v in enumerate(s[:-1]) if v < 0.5), None)
                hit += flagged == c["bad"]
                miss += flagged is None
            return hit / n, miss / n

        orm_acc, prm_acc = verdict_acc(orm_s, False), verdict_acc(prm_s, True)
        orm_loc, orm_miss = locate(orm_s)
        prm_loc, prm_miss = locate(prm_s)
        print(f"  final verdict: ORM {orm_acc:.1%}, PRM {prm_acc:.1%}; first mistake found: ORM {orm_loc:.1%}, "
              f"PRM {prm_loc:.1%}")

        # Average score by position relative to the planted mistake.
        def profile(scores):
            acc = {}
            for c, s in zip(test_ch, scores):
                if c["bad"] < 0:
                    continue
                for k, v in enumerate(s[:-1]):
                    acc.setdefault(k - c["bad"], []).append(100 * v)
            return [(d, sum(v) / len(v)) for d, v in sorted(acc.items()) if len(v) >= 20]

        def clean_profile(scores):
            acc = {}
            for c, s in zip(test_ch, scores):
                if c["bad"] >= 0:
                    continue
                n = len(c["steps"])
                for k, v in enumerate(s[:-1]):
                    acc.setdefault(k - n, []).append(100 * v)
            return [(d, sum(v) / len(v)) for d, v in sorted(acc.items()) if len(v) >= 20]

        story_wrong, story_clean = process_story(profile(orm_s), profile(prm_s), clean_profile(orm_s),
                                                 clean_profile(prm_s))
        examples = [i for i, c in enumerate(test_ch) if c["bad"] >= 1 and len(c["steps"]) >= 5][:3] + \
                   [next(i for i, c in enumerate(test_ch) if c["bad"] < 0 and len(c["steps"]) >= 5)]
        cards = [chain_card(test_ch[i], orm_s[i], prm_s[i]) for i in examples]
        caps = [f"planted mistake: step {test_ch[i]['bad'] + 1} ({test_ch[i]['kind']})" if test_ch[i]["bad"] >= 0
                else "no mistake" for i in examples]
        parts += [
            R.h3("2. Outcome vs process reward models"),
            R.intro(
                "<b>The setup.</b> Arithmetic word problems with step-by-step solutions, generated by code, so "
                "the truth is known exactly. Half the solutions have one planted mistake: an <b>arithmetic "
                "slip</b> (<code>17 + 8 = 26</code>) or a <b>misread number</b> (writes <code>+ 6</code> when "
                "the problem said 8); every later step carries the wrong value forward correctly. "
                "Same backbone, same data, two ways to label it:<br>"
                "• <b>ORM</b> (outcome RM): every token of the solution is labelled with one bit, <i>is the "
                "final answer right?</i> Its score at any point is a guess at how the story ends.<br>"
                "• <b>PRM</b> (process RM): the end of each step is labelled <i>is everything so far right?</i> "
                "That needs someone (or something) to check every step, which is far more expensive to "
                "collect."),
            R.slider(cards, caps, "Held-out solutions, scored after every step", interval_ms=2500),
            R.explain("each row is one line of the solution; the two columns are what each model says once it "
                      "has read that line.",
                      story_wrong),
            R.line_chart({"ORM": profile(orm_s), "PRM": profile(prm_s)},
                         "Average score around the planted mistake (wrong solutions)",
                         "steps relative to the mistake (0 = the bad step)", "score (%)", width=560,
                         ylim=(0, 100), markers=True),
            R.table(["", "ORM", "PRM"], [
                ["calls the final answer right/wrong correctly", f"{orm_acc:.0%}", f"{prm_acc:.0%}"],
                ["wrong solutions: first step flagged (&lt;50%) is the planted one", f"{orm_loc:.0%}", f"{prm_loc:.0%}"],
                ["wrong solutions: no step flagged at all", f"{orm_miss:.0%}", f"{prm_miss:.0%}"],
            ], caption=f"{len(test_ch)} held-out chains, half with a mistake"),
            R.line_chart({"ORM": clean_profile(orm_s), "PRM": clean_profile(prm_s)},
                         "Average score on correct solutions", "steps before the end (−1 = last step)",
                         "score (%)", width=560, ylim=(0, 100), markers=True),
            R.explain("bottom chart: solutions with no mistake at all.",
                      story_clean),
        ]

    if "judge" in parts_on:
        if test is None:
            tmp = lm.tokenizer(lm.INSTRUCT)
            test = load_pairs("test", args.test, lambda p, r: tmp.apply_chat_template(
                [{"role": "user", "content": p}, {"role": "assistant", "content": r}], tokenize=True,
                return_dict=False))
        jt = test[:min(len(test), 300)]
        rows, bias_items, judge_stats = [], [], []
        for name in [j for j in args.judges.split(",") if j]:
            R.live(R.progress(f"Part 3: asking {name} to judge {len(jt)} pairs in both orders", 0.9))
            pa = judge_pairs(name, jt)
            cf, rf = pa["chosen_first"], pa["rejected_first"]
            acc_cf = sum(p > .5 for p in cf) / len(jt)  # chosen is A: right when it says A
            acc_rf = sum(p < .5 for p in rf) / len(jt)  # chosen is B: right when it says B
            consistent = sum((a > .5) != (b > .5) for a, b in zip(cf, rf)) / len(jt)
            says_a = (sum(p > .5 for p in cf) + sum(p > .5 for p in rf)) / (2 * len(jt))
            both = sum((a > .5) and (b < .5) for a, b in zip(cf, rf)) / len(jt)
            short = name.split("/")[-1]
            print(f"  judge {short}: acc {acc_cf:.1%} / {acc_rf:.1%}, consistent {consistent:.1%}, says A {says_a:.1%}")
            rows.append([short, f"{acc_cf:.0%}", f"{acc_rf:.0%}", f"{both:.0%}", f"{consistent:.0%}", f"{says_a:.0%}"])
            bias_items.append((short, 100 * says_a))
            judge_stats.append((short, acc_cf, acc_rf, both, consistent, says_a))
        parts += [
            R.h3("3. LLM-as-a-judge"),
            R.intro(
                "<b>The setup.</b> No training at all: show a chat model the prompt and two answers and ask "
                "<i>which is better, A or B?</i> The judge's verdict is read straight off its next-token "
                "probabilities for 'A' and 'B'. Every pair is asked twice, once with the preferred answer as A "
                "and once as B. A fair judge gives the same winner both times."),
            R.table(["judge", "accuracy, preferred shown as A", "… shown as B", "right both ways",
                     "same winner both ways", "says 'A'"], rows,
                    caption=f"{len(jt)} held-out UltraFeedback pairs, each asked in both orders"),
            R.bars(bias_items, "How often the judge picks whichever answer came first", unit="%", fmt="{:.0f}",
                   width=560, colors=[R.ORANGE] * len(bias_items)),
            R.explain("a judge with no position bias says 'A' 50% of the time, because the preferred answer is "
                      "first exactly half the time.",
                      judge_story(judge_stats)),
        ]

    parts.append(R.takeaways([
        "A reward model is a language model with a one-number head, trained on <i>pairs</i>: only "
        "reward differences are learned, so its numbers have no units.",
        "It learns whatever separates chosen from rejected, and that can include shortcuts. Section 1 checks "
        "the classic one, length, against the data instead of assuming it.",
        "Rewards arrive once, at the end of an answer. A process RM grades each step and points at the "
        "mistake; an outcome RM behaves like a value function, predicting how the answer will end.",
        "An LLM judge needs no training but brings its own biases, starting with which answer it read first.",
    ]))
    return parts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
