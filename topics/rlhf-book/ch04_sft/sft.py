"""Chapter 4: instruction fine-tuning (SFT) teaches a pretrained model to take turns.

A pretrained model continues text. Instruction tuning trains it on (prompt, response)
conversations written in a chat template, with the loss on the response only, so it
learns the format of a turn: answer, then stop.

Today's "base" models have already seen chat data in pretraining (Qwen2.5-0.5B answers
in its own <|im_start|> template out of the box), so to watch the format being learned
from nothing, this example gives the model a template it has never seen: three brand-new
special tokens.

    <|user|>
    {prompt}<|end|>
    <|assistant|>
    {response}<|end|>          <- loss only on the response and its <|end|>

Part 1 trains on 3,000 human-written conversations (no_robots) and checks in at
checkpoints: per-token loss, the chance of saying <|end|> where the human stopped, how
often it stops on its own, and the same prompts answered each time.
Part 2 asks the LIMA question: how many examples does the format take? 100, 300, 1,000
and 3,000, judged by a public reward model.

    python -m ch04_sft.sft                 # both parts, about 25 minutes on the GPU
    python -m ch04_sft.sft --sizes ""      # part 1 only
"""

from __future__ import annotations

import argparse
import logging
import math
import random
import time

import torch

import lm
import report as R

log = logging.getLogger(__name__)

NEW = ["<|user|>", "<|assistant|>", "<|end|>"]
REEL_PROMPTS = [
    "What is the capital of Australia?",
    "Give me three tips for sleeping better.",
    "Write a haiku about a cat watching rain.",
    "Explain what a black hole is to a 7 year old.",
]


# ── data ────────────────────────────────────────────────────────────────────────

def add_template(tok, model) -> dict[str, int]:
    """Register the new tokens and start their embeddings at the mean of all the others.
    Qwen2.5-0.5B ties input and output embeddings, so this one row is both how the model
    reads <|end|> and how strongly it wants to say it.

    The rows also get their own learning rate (NEW_TOKEN_LR, 50x the rest). Adam moves
    every weight by about the learning rate per step, whatever the gradient's size, so at
    a fine-tuning rate a brand-new row crawls: measured, <|end|> went from 17.8 to 15.1
    nats in 25 steps at 2e-5. Raising the rate for the whole model instead fixed the row
    but damaged everything else (content loss 2.43 -> 2.70 at 1e-4). The rows are tied
    into one 151,936-row matrix, so the fast part is a small separate offset `delta`,
    added on the way in (embedding) and on the way out (logits) by two hooks."""
    tok.add_special_tokens({"additional_special_tokens": NEW})
    ids = {t: tok.convert_tokens_to_ids(t) for t in NEW}
    emb = model.get_input_embeddings()
    first = min(ids.values())
    assert max(ids.values()) < emb.weight.shape[0], "vocabulary needs resizing"
    assert sorted(ids.values()) == list(range(first, first + len(NEW)))
    with torch.no_grad():
        mean = emb.weight[:first].mean(0)
        for i in ids.values():
            emb.weight[i] = mean
    delta = torch.nn.Parameter(torch.zeros(len(NEW), emb.weight.shape[1], device=emb.weight.device))

    def on_embed(module, inputs, out):
        x = inputs[0]
        new = (x >= first) & (x < first + len(NEW))
        if new.any():
            out = out + new[..., None] * delta.to(out.dtype)[(x - first).clamp(0, len(NEW) - 1)]
        return out

    def on_logits(module, inputs, out):
        extra = inputs[0].to(delta.dtype) @ delta.T
        return torch.cat([out[..., :first], out[..., first:first + len(NEW)] + extra.to(out.dtype),
                          out[..., first + len(NEW):]], dim=-1)

    emb.register_forward_hook(on_embed)
    model.get_output_embeddings().register_forward_hook(on_logits)
    object.__setattr__(model, "new_token_delta", delta)  # not registered: own optimizer group
    return ids


NEW_TOKEN_LR = 1e-3
STOP_BUDGET = 320


def render(tok, prompt: str, response: str | None = None) -> tuple[list[int], list[int]]:
    """(prompt_ids, completion_ids) in the new template. Completion = response + <|end|>."""
    p = tok(f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n", add_special_tokens=False).input_ids
    c = tok(f"{response}<|end|>", add_special_tokens=False).input_ids if response is not None else []
    return p, c


def load_conversations(split: str) -> list[tuple[str, str]]:
    from datasets import load_dataset
    rows = load_dataset("HuggingFaceH4/no_robots", split=split)
    out = []
    for r in rows:
        m = r["messages"]
        if len(m) == 2 and m[0]["role"] == "user" and m[1]["role"] == "assistant":
            out.append((m[0]["content"], m[1]["content"]))
    return out


def encode_all(tok, convs, max_len: int = 512):
    out = []
    for p, r in convs:
        pi, ci = render(tok, p, r)
        if len(pi) + len(ci) <= max_len:
            out.append((pi, ci))
    return out


# ── measuring ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def heldout_stats(model, tok, held, end_id: int) -> dict:
    """Per-token loss split into the <|end|> token vs everything else, and the chance the
    model gives <|end|> exactly where the human stopped."""
    model.eval()
    end_nll, content_nll, n_content = [], 0.0, 0
    for i in range(0, len(held), 16):
        ids, attn, cmask = lm.pad_batch(held[i:i + 16], tok.pad_token_id)
        lp = lm.token_logprobs(model, ids, attn)
        is_end = (ids == end_id).float() * cmask
        content = cmask - is_end
        content_nll += float(-(lp * content).sum())
        n_content += float(content.sum())
        end_nll += (-lp[is_end.bool()]).tolist()
    model.train()
    return {"end_nll": sum(end_nll) / len(end_nll), "content_nll": content_nll / n_content,
            "p_end": sum(math.exp(-x) for x in end_nll) / len(end_nll)}


def stops(sample: lm.Sample, end_id: int) -> str:
    if not sample.finished:
        return "rambled"
    return "stopped" if sample.ids[-1] == end_id else "other stop"


def generate(model, tok, prompts, end_id, max_new=200, temperature=0.0, seed=0):
    lm.seed_all(seed)
    texts = [tok.decode(render(tok, p)[0]) for p in prompts]
    stop_ids = [end_id, tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    return [s[0] for s in lm.sample(model, tok, texts, n=1, max_new_tokens=max_new,
                                    temperature=temperature, stop_ids=stop_ids)]


# ── training ────────────────────────────────────────────────────────────────────

def train(model, tok, data, epochs: float, lr: float = 2e-5, batch: int = 16, micro: int = 8,
          checkpoints=(), on_checkpoint=None, seed: int = 0):
    """Plain SFT: shuffle, batch, masked NLL, AdamW, cosine schedule."""
    rng = random.Random(seed)
    steps = max(1, int(len(data) * epochs / batch))
    order = []
    while len(order) < steps * batch:
        e = list(range(len(data)))
        rng.shuffle(e)
        order += e
    groups = [{"params": list(model.parameters()), "lr": lr}]
    if hasattr(model, "new_token_delta"):
        groups.append({"params": [model.new_token_delta], "lr": NEW_TOKEN_LR})
    opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lm.cosine_lr(s, steps, warmup=max(1, steps // 20)))
    losses = []
    if on_checkpoint and 0 in checkpoints:
        on_checkpoint(0, losses)
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = order[(step - 1) * batch: step * batch]
        total = 0.0
        n_tok = sum(sum(data[i][2]) if len(data[i]) > 2 else len(data[i][1]) for i in idx)
        for m in range(0, batch, micro):
            ids, attn, cmask = lm.pad_batch([data[i] for i in idx[m:m + micro]], tok.pad_token_id)
            lp = lm.token_logprobs(model, ids, attn)
            loss = -(lp * cmask).sum() / n_tok  # mean over every completion token in the batch
            loss.backward()
            total += float(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append((step, total))
        if step % 25 == 0:
            log.info("  step %d/%d  loss %.3f  (%.1fs/step)", step, steps, total, (time.time() - t0) / step)
        if on_checkpoint and step in checkpoints:
            on_checkpoint(step, losses)
    return losses, steps


# ── report pieces ───────────────────────────────────────────────────────────────

def template_view(tok, prompt, response) -> str:
    p, c = render(tok, prompt, response)
    toks = lm.decode_tokens(tok, p + c)
    colors, tips = [], []
    for i, t in enumerate(toks):
        trained = i >= len(p)
        if t in NEW:
            colors.append(R._mix(R.ORANGE if trained else R.VIOLET, 0.75))
            tips.append("trained: the stop signal" if trained else "template token, not trained")
        elif trained:
            colors.append(R._mix(R.BLUE, 0.45))
            tips.append("response: trained")
        else:
            colors.append(R._mix(R.MUTED, 0.25))
            tips.append("prompt: context only, no loss")
    key = (f'<span class="pill" style="background:{R._mix(R.VIOLET, .75)}">template token (not trained)</span>'
           f'<span class="pill" style="background:{R._mix(R.MUTED, .25)}">prompt (no loss)</span>'
           f'<span class="pill" style="background:{R._mix(R.BLUE, .45)}">response (trained)</span>'
           f'<span class="pill" style="background:{R._mix(R.ORANGE, .75)}">&lt;|end|&gt; (trained: when to stop)</span>')
    return (R.tokens(toks, colors=colors, tips=tips, special=set(NEW),
                     label=f"One training example, {len(p) + len(c)} tokens, {len(c)} of them trained")
            + f"<div>{key}</div>")


@torch.no_grad()
def loss_strip(model, tok, prompt, response, label, vmax=8.0) -> str:
    p, c = render(tok, prompt, response)
    ids, attn, _ = lm.pad_batch([(p, c)], tok.pad_token_id)
    lp = lm.token_logprobs(model, ids, attn)[0].tolist()
    nll = [-x for x in lp[len(p):]]
    toks = lm.decode_tokens(tok, c)
    tips = [f"loss {v:.2f} nats (chance it guessed this token: {math.exp(-v):.0%})" for v in nll]
    return R.tokens(toks, nll, vmax=vmax, diverging=False, pos=R.RED, tips=tips, special=set(NEW),
                    label=f"{label}: average {sum(nll) / len(nll):.2f} nats per token, "
                          f"&lt;|end|&gt; {nll[-1]:.2f} nats")


@torch.no_grad()
def p_end_strip(model, tok, prompt, response, end_id, label) -> str:
    """At every position of a human response: the chance the model would stop here."""
    p, c = render(tok, prompt, response)
    ids, attn, _ = lm.pad_batch([(p, c)], tok.pad_token_id)
    with torch.autocast(lm.DEVICE, dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=attn).logits[0].float()
    probs = torch.softmax(logits, -1)[:, end_id].tolist()
    # probs[t] = P(next token is <|end|> | tokens up to t); show it on the token it follows
    vals = probs[len(p) - 1: len(p) + len(c) - 1]
    toks = lm.decode_tokens(tok, c)
    tips = [f"after this point, P(<|end|>) = {v:.1%}" for v in vals]
    shown = [math.sqrt(v) for v in vals]  # sqrt so a 5% blip is still visible next to 99%
    return R.tokens(toks, shown, vmax=1.0, diverging=False, pos=R.ORANGE, tips=tips, special=set(NEW),
                    label=label)


def reel_frame(rows) -> str:
    cards = []
    for prompt, s, verdict in rows:
        color = {"stopped": R.GOOD, "rambled": R.BAD, "other stop": R.WARN}[verdict]
        icon = {"stopped": "✓ stopped with &lt;|end|&gt;", "rambled": f"✗ never stopped (cut at {STOP_BUDGET} tokens)",
                "other stop": "△ stopped with an old token"}[verdict]
        meta = f'<span style="color:{color}">{icon}</span> · {len(s.ids)} tokens'
        cards.append(R.chat_card(prompt, s.text, meta=meta, width=480))
    return R.row(*cards)


# ── main ────────────────────────────────────────────────────────────────────────

def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=3000, help="conversations in the main run")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--sizes", default="100,300,1000", help="extra dataset sizes for part 2, '' to skip")
    ap.add_argument("--heldout", type=int, default=120)
    ap.add_argument("--judge", type=int, default=64, help="held-out prompts scored by the reward model")
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args(argv)
    lm.guard()
    random.seed(0)

    tok = lm.tokenizer(lm.BASE)
    tok.padding_side = "left"
    convs = load_conversations("train")
    random.Random(0).shuffle(convs)
    test = load_conversations("test")
    random.Random(1).shuffle(test)

    model = lm.load(lm.BASE, train=True)
    ids = add_template(tok, model)
    end_id = ids["<|end|>"]
    data = encode_all(tok, convs[: args.train + 200])[: args.train]
    held = encode_all(tok, test)[: args.heldout]
    judge_prompts = [p for p, _ in test[200: 200 + args.judge]]
    show_p, show_r = next((p, r) for p, r in test if 25 < len(tok(r).input_ids) < 70)
    print(f"{len(data)} training conversations, {len(held)} held out; new token ids {ids}")

    # Snapshots of the base model, before any training.
    base_loss = loss_strip(model, tok, show_p, show_r, "Before training")
    base_pend = p_end_strip(model, tok, show_p, show_r, end_id, "Before training: where would it stop?")

    # How often a model ends its own turn, within STOP_BUDGET tokens. Some human answers are
    # longer than that, so the humans' own rate is the ceiling to compare against.
    stop_set = test[120:152]
    human_fit = sum(len(tok(r).input_ids) < STOP_BUDGET for _, r in stop_set) / len(stop_set)
    print(f"human answers to the stop-test prompts that fit in {STOP_BUDGET} tokens: {human_fit:.0%}")

    steps_total = max(1, int(len(data) * args.epochs / 16))
    ckpts = sorted({0, 5, 10, 20, 40, 80, 160, steps_total} | {s for s in (320,) if s < steps_total})
    curves = {"end": [], "content": [], "p_end": [], "stop": []}
    reel, reel_caps = [], []
    title = "<h2>Chapter 4: Instruction fine-tuning</h2>"
    R.set_live_title(title)

    def on_checkpoint(step, losses):
        st = heldout_stats(model, tok, held, end_id)
        gens = generate(model, tok, REEL_PROMPTS + [p for p, _ in stop_set], end_id, max_new=STOP_BUDGET)
        verdicts = [stops(s, end_id) for s in gens]
        stop_rate = sum(v == "stopped" for v in verdicts[len(REEL_PROMPTS):]) / (len(gens) - len(REEL_PROMPTS))
        curves["end"].append((step, st["end_nll"]))
        curves["content"].append((step, st["content_nll"]))
        curves["p_end"].append((step, 100 * st["p_end"]))
        curves["stop"].append((step, 100 * stop_rate))
        reel.append(reel_frame(list(zip(REEL_PROMPTS, gens, verdicts))))
        reel_caps.append(f"after {step} steps ({step * 16:,} conversations seen): stops on its own in "
                         f"{stop_rate:.0%} of 32 held-out prompts; held-out P(&lt;|end|&gt;) where the "
                         f"human stopped = {st['p_end']:.0%}")
        print(f"step {step:4d}: end-token loss {st['end_nll']:.2f}, content loss {st['content_nll']:.2f}, "
              f"P(end) {st['p_end']:.1%}, stops {stop_rate:.0%}")
        R.live(R.progress(f"Part 1: training, step {step} of {steps_total}", step / steps_total),
               learning_charts(curves, losses, human_fit), R.slider(reel, reel_caps, "The same prompts, as training goes on"))

    print(f"Part 1: SFT on {len(data)} conversations x {args.epochs:g} epochs = {steps_total} steps")
    losses, _ = train(model, tok, data, args.epochs, lr=args.lr, checkpoints=ckpts, on_checkpoint=on_checkpoint)

    final_loss = loss_strip(model, tok, show_p, show_r, "After training")
    final_pend = p_end_strip(model, tok, show_p, show_r, end_id, "After training: where would it stop?")
    main_gens = generate(model, tok, judge_prompts, end_id, max_new=300, temperature=0.7)
    del model
    lm.guard()

    # Part 2: dataset size.
    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    sweep = {args.train: main_gens}
    for n in sizes:
        print(f"Part 2: SFT on {n} conversations x {args.epochs:g} epochs")
        m = lm.load(lm.BASE, train=True)
        add_template(tok, m)
        train(m, tok, data[:n], args.epochs, lr=args.lr)
        sweep[n] = generate(m, tok, judge_prompts, end_id, max_new=300, temperature=0.7)
        del m
        lm.guard()

    # References: the untrained base in the new template, the base in Qwen's own template
    # (which it saw in pretraining), and Qwen's fully post-trained Instruct model.
    base = lm.load(lm.BASE)
    add_template(tok, base)
    base_new = generate(base, tok, judge_prompts, end_id, max_new=300, temperature=0.7)
    qtok = lm.tokenizer(lm.BASE)
    qtexts = [lm.chat(lm.tokenizer(lm.INSTRUCT), p) for p in judge_prompts]
    base_qwen = [s[0] for s in lm.sample(base, qtok, qtexts, max_new_tokens=300, temperature=0.7)]
    del base
    lm.guard()
    inst = lm.load(lm.INSTRUCT)
    itok = lm.tokenizer(lm.INSTRUCT)
    instruct = [s[0] for s in lm.sample(inst, itok, [lm.chat(itok, p) for p in judge_prompts],
                                        max_new_tokens=300, temperature=0.7)]
    del inst
    lm.guard()

    rm = lm.RewardModel()

    def judge(samples):
        return rm.score(judge_prompts, [s.text for s in samples])

    rows = [("base, new template (0 examples)", base_new),
            *[(f"SFT on {n:,} examples", sweep[n]) for n in sorted(sweep)],
            ("base, Qwen's own template (seen in pretraining)", base_qwen),
            ("Qwen2.5-0.5B-Instruct (Qwen's full post-training)", instruct)]
    table_rows, bar_items = [], []
    for name, gens in rows:
        sc = judge(gens)
        stop = sum(g.finished for g in gens) / len(gens)
        mean = sum(sc) / len(sc)
        table_rows.append([R.esc(name), f"{mean:+.2f}", f"{stop:.0%}",
                           f"{sum(len(g.ids) for g in gens) / len(gens):.0f}"])
        bar_items.append((name, mean))
        print(f"  {name:55s} reward {mean:+.2f}  stops {stop:.0%}")
    del rm
    lm.guard()

    # A reward-model view of one prompt across sizes.
    pick = 3
    size_cards = [R.chat_card(judge_prompts[pick], g[pick].text, title=name, width=480,
                              meta=f"{len(g[pick].ids)} tokens · {'stopped' if g[pick].finished else 'cut off'}")
                  for name, g in rows]

    parts = [
        title,
        R.intro(
            "<b>What this is.</b> A pretrained model only continues text. <b>Instruction fine-tuning</b> "
            "(SFT, supervised fine-tuning) shows it thousands of conversations written in a <b>chat "
            "template</b>, and trains it to produce the assistant's turn, one token at a time, with the "
            "same next-token loss as pretraining. The prompt is masked out of the loss: it is context, not "
            "something to imitate. What the model mostly learns is the <i>shape</i> of a turn: answer the "
            "question, then say the end-of-turn token. <br><br><b>A twist.</b> Qwen2.5-0.5B is a 'base' "
            "model, but like most modern base models it has already seen chat data in pretraining and "
            "answers fine in Qwen's own template. To watch the format being learned from scratch, this run "
            "teaches it a <b>new template with three tokens it has never seen</b>: "
            "<code>&lt;|user|&gt;</code>, <code>&lt;|assistant|&gt;</code>, <code>&lt;|end|&gt;</code>. "
            f"Data: {len(data):,} human-written conversations from <code>no_robots</code>."),
        R.h3("1. The chat template, token by token"),
        template_view(tok, show_p, show_r),
        R.explain(
            "every box is one token, exactly what the model reads. Hover any token to see its role.",
            "the loss only ever touches the blue and orange tokens. The orange <code>&lt;|end|&gt;</code> is one "
            "token out of hundreds, but it is the one that turns a text-continuer into an assistant that "
            "takes turns."),
        R.h3("2. Learning to stop"),
        learning_charts(curves, losses, human_fit),
        R.explain(
            "the left chart is the held-out loss per token, split into the single <code>&lt;|end|&gt;</code> "
            "token and every other response token. The right chart is what that buys: the chance the model "
            "puts on <code>&lt;|end|&gt;</code> exactly where the human stopped, and how often it ends its "
            f"own answers (32 held-out prompts, greedy decoding, cut off at {STOP_BUDGET} tokens; the human answers "
            f"to those prompts fit in {STOP_BUDGET} tokens {human_fit:.0%} of the time, the dashed line).",
            f"two different speeds. The content loss falls from {curves['content'][0][1]:.2f} to "
            f"{curves['content'][1][1]:.2f} nats in the first 5 steps, as the model learns to read the new "
            f"template, and then hardly moves again (it ends at {curves['content'][-1][1]:.2f}; the second epoch "
            "slightly overfits). The model already knew how to write. The <code>&lt;|end|&gt;</code> token starts "
            f"at {curves['end'][0][1]:.1f} nats, a one-in-{math.exp(min(curves['end'][0][1], 40)):,.0f} guess, and "
            f"is down to {min(v for _, v in curves['end']):.1f} within a few dozen steps: that is the part of a turn "
            "it did not know."),
        R.row(base_pend, final_pend),
        R.explain(
            "the same held-out human answer. Orange = the chance the model would say <code>&lt;|end|&gt;</code> "
            "right after that token (hover for the number).",
            "before training there is no orange anywhere. After, the model saves almost all of it for the "
            "true end, with small blips at places where an answer <i>could</i> plausibly finish."),
        R.h3("3. The same prompts, as training goes on"),
        R.slider(reel, reel_caps, "Greedy answers to four fixed prompts at each checkpoint"),
        R.explain("drag the slider or press Play. Green = the model ended its own turn with <code>&lt;|end|&gt;</code>.",
                  "step 0 is the base model in a template it cannot read: it has no idea a turn should end."),
        R.h3("4. Which tokens got easier"),
        R.row(base_loss, final_loss),
        R.scale_legend("easy (0 nats)", "surprising (8+ nats)", diverging=False, pos=R.RED),
        R.explain("redder = the model found that token more surprising (higher loss). Hover for the "
                  "chance it gave the true token.",
                  "the <code>&lt;|end|&gt;</code> token goes from the reddest token to invisible, and so does the "
                  "opening of the answer (how an assistant starts a turn). The words that carry this particular "
                  "answer's content stay red: no amount of format training makes them predictable. That is the "
                  "'superficial alignment' idea from the chapter: SFT mostly teaches the style and shape of a "
                  "turn, on top of knowledge that pretraining already put there."),
    ]
    if sizes:
        parts += [
            R.h3("5. How many examples does it take?"),
            R.bars(bar_items, "Average reward of answers to 64 held-out prompts (Skywork-Reward-V2-0.6B)",
                   fmt="{:+.2f}", width=760,
                   colors=[R.MUTED] + [R.BLUE] * len(sweep) + [R.VIOLET, R.AQUA]),
            R.table(["model", "reward (higher = better)", "ends its own turn", "avg tokens"], table_rows),
            R.explain(
                "a public reward model scores each answer (more on reward models in chapter 5). The scale "
                "has no units: only differences mean anything. Answers are sampled at temperature 0.7, up to "
                "300 tokens, so a model that never stops gets cut off mid-sentence and scores worse.",
                size_story(bar_items, table_rows)),
            R.slider(size_cards, [r[0] for r in rows], "One held-out prompt, answered by each model", interval_ms=1500),
        ]
    parts.append(R.takeaways([
        "SFT is the pretraining loss, with a mask: the model is graded only on the assistant's turn.",
        "The chat template is learned, not built in. One token, <code>&lt;|end|&gt;</code>, is what makes a "
        "model take turns, and it is learned within a few dozen steps.",
        "Format and content learn on different clocks: the content loss drops once, in the first few steps, "
        "then stays flat (the model already knew how to write); the end token takes a few dozen steps.",
        "Modern 'base' models are already part-way to chat models, which is why a small, high-quality SFT set "
        "goes a long way (the LIMA result the chapter discusses).",
    ]))
    return parts


def size_story(bar_items, table_rows) -> str:
    """The dataset-size verdict, written from the measured scores rather than expected ones."""
    score = dict(bar_items)
    stop = {R.esc(n): r[2] for (n, _), r in zip(bar_items, table_rows)}
    sft = sorted(((int(n.split()[2].replace(",", "")), v) for n, v in score.items() if n.startswith("SFT on")))
    own = next(v for n, v in score.items() if "own template" in n)
    inst = next(v for n, v in score.items() if "Instruct" in n)
    noise = 0.5  # one seed, 64 prompts: differences under about half a point are noise
    first_beat = next((n for n, v in sft if v > own + noise), None)
    parts = [", ".join(f"{n:,} examples {v:+.2f} (ends its turn {stop[R.esc(f'SFT on {n:,} examples')]})" for n, v in sft) + "."]
    if first_beat:
        parts.append(f"By {first_beat:,} examples the fine-tuned model clearly beats the base model answering in Qwen's own "
                     f"template ({own:+.2f}, which it had already seen in pretraining): {first_beat:,} good conversations "
                     "are worth more than whatever chat data was mixed into pretraining. Differences under about "
                     f"{noise} are noise at this size (one seed, 64 prompts).")
    parts.append(f"The gap that is left, up to Qwen's Instruct model ({inst:+.2f}), is what millions of examples plus "
                 "preference training (chapters 5 to 8) buy.")
    return " ".join(parts)


def learning_charts(curves, losses, human_fit=None) -> str:
    train_curve = [(s, l) for s, l in losses[:: max(1, len(losses) // 150)]]
    return R.row(
        R.line_chart({"<|end|> token": curves["end"], "every other token": curves["content"]},
                     "Held-out loss per token", "training step", "nats (lower = better)", width=480),
        R.line_chart({"P(<|end|>) where the human stopped": curves["p_end"],
                      "answers that end on their own": curves["stop"]},
                     "Has it learned to stop?", "training step", "%", width=520, ylim=(0, 100),
                     hline=(100 * human_fit, "humans") if human_fit is not None else None),
        R.line_chart({"training loss": train_curve} if train_curve else {"training loss": [(0, 0)]},
                     "Training loss (per batch of 16)", "training step", "nats", width=420),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
