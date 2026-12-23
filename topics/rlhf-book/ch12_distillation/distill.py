"""Chapter 12: synthetic data and distillation, off-policy vs on-policy.

A bigger model (the teacher, Qwen2.5-1.5B-Instruct) is better at grade-school maths than
a small one (the student, Qwen2.5-0.5B-Instruct). Two ways to pass that on:

  off-policy  the teacher writes solutions (keeping only the correct ones: rejection
              sampling with a checker), and the student is fine-tuned on them. This is
              how most synthetic-data pipelines work.
  on-policy   the STUDENT writes the solutions, and the teacher grades every token: at each
              position, how far is the student's next-token distribution from what the
              teacher would say there? The loss is that reverse KL, summed over the
              student's own tokens. Dense feedback, on exactly the mistakes the student
              actually makes.

Same tokenizer for both (one Qwen2.5 family), so the per-token comparison is exact.

    python -m ch12_distillation.distill           # about 45 minutes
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
from ch04_sft.sft import train as sft_train
from ch07_rlvr.rlvr import SYSTEM, accuracy, correct, load_gsm8k

log = logging.getLogger(__name__)

TEACHER = "Qwen/Qwen2.5-1.5B-Instruct"


def reverse_kl_tokens(student, teacher, ids, attn, cmask, grad: bool = True):
    """KL(student || teacher) of the next-token distribution at every completion position,
    over the full vocabulary. [B, L]."""
    with torch.autocast(lm.DEVICE, dtype=torch.bfloat16):
        s_logits = student(input_ids=ids, attention_mask=attn).logits[:, :-1]
        with torch.no_grad():
            t_logits = teacher(input_ids=ids, attention_mask=attn).logits[:, :-1]
    V = min(s_logits.shape[-1], t_logits.shape[-1])  # 1.5B and 0.5B pad the vocab differently
    # Only completion positions: full-vocab fp32 over the prompt too would be most of the memory.
    pos = cmask[:, 1:].bool()
    s = F.log_softmax(s_logits[pos][:, :V].float(), -1)
    t = F.log_softmax(t_logits[pos][:, :V].float(), -1)
    kl = torch.zeros(pos.shape, device=s.device, dtype=s.dtype)
    kl[pos] = (s.exp() * (s - t)).sum(-1)
    return F.pad(kl, (1, 0))


def on_policy_distill(student, teacher, tok, problems, steps: int, batch: int = 32, lr: float = 1e-6,
                      max_new: int = 320, on_step=None):
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0)
    rng = random.Random(0)
    hist = []
    t0 = time.time()
    for step in range(1, steps + 1):
        qs = [problems[rng.randrange(len(problems))][0] for _ in range(batch)]
        out = lm.sample(student, tok, [lm.chat(tok, q, SYSTEM) for q in qs], n=1, max_new_tokens=max_new,
                        temperature=1.0, batch_size=batch)
        flat = [g[0] for g in out if g[0].ids]
        tot = 0.0
        for i in range(0, len(flat), 4):
            ids, attn, cmask = lm.pad_batch([(s.prompt_ids, s.ids) for s in flat[i:i + 4]], tok.pad_token_id)
            kl = reverse_kl_tokens(student, teacher, ids, attn, cmask)
            loss = kl.sum() / sum(len(s.ids) for s in flat)
            loss.backward()
            tot += float(loss)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        hist.append({"step": step, "kl": tot, "len": sum(len(x.ids) for x in flat) / max(1, len(flat)),
                     "finished": sum(x.finished for x in flat) / max(1, len(flat))})
        if step % 10 == 0:
            log.info("  on-policy step %d/%d  reverse KL %.3f/token  len %.0f  (%.1fs/step)", step, steps, tot,
                     hist[-1]["len"], (time.time() - t0) / step)
        if on_step:
            on_step(step, hist)
    return hist


@torch.no_grad()
def disagreement_strip(student, teacher, tok, sample, key, label) -> str:
    ids, attn, cmask = lm.pad_batch([(sample.prompt_ids, sample.ids)], tok.pad_token_id)
    kl = reverse_kl_tokens(student, teacher, ids, attn, cmask, grad=False)[0, len(sample.prompt_ids):].tolist()
    toks = lm.decode_tokens(tok, sample.ids)
    vmax = max(1e-6, sorted(kl)[int(0.97 * (len(kl) - 1))])
    ok = "✓ right" if correct(sample.text, key) else "✗ wrong"
    return R.tokens(toks, kl, vmax=vmax, diverging=False, pos=R.RED, tips=[f"KL(student ‖ teacher) = {x:.2f} nats" for x in kl],
                    label=f"{label} ({ok}, key {key}): {len(kl)} tokens, {sum(kl) / max(1, len(kl)):.2f} nats per "
                          f"token, {sum(kl):.1f} in total"), kl


def strip_story(kl_before, kl_after) -> str:
    """Section 1's 'what to notice', measured on the two strips."""
    def top_share(kl):
        m = sorted(kl, reverse=True)
        return sum(m[:max(1, len(m) // 10)]) / (sum(m) or 1.0)
    mb, ma = sum(kl_before) / len(kl_before), sum(kl_after) / len(kl_after)
    out = [f"The disagreement is concentrated: the top 10% of tokens carry {top_share(kl_before):.0%} of it before "
           f"training (an even spread would be 10%). That is the signal on-policy distillation trains on: per "
           "token, not one reward for the whole answer."]
    if ma < 0.8 * mb:
        out.append(f"After training the student agrees with the teacher more, token for token ({mb:.2f} → {ma:.2f} "
                   f"nats per token)")
        out.append(f", though its answer is {'longer' if len(kl_after) > len(kl_before) else 'shorter'} "
                   f"({len(kl_before)} → {len(kl_after)} tokens), so the totals are not comparable.")
    else:
        out.append(f"Per token the disagreement barely changes ({mb:.2f} → {ma:.2f} nats).")
    return "".join(out[:1]) + " " + "".join(out[1:])


def result_story(res, curve, hist, n_test) -> str:
    """Section 2's 'what to notice', from the measured accuracies and curves."""
    se = 100 * (0.3 * 0.7 / n_test) ** 0.5  # binomial noise at ~30%, in points
    before, off, on, teacher = res["student, before"], res["off-policy (SFT on teacher solutions)"], \
        res["on-policy (reverse KL to the teacher)"], res["teacher (1.5B)"]
    out = [f"Each accuracy is ±{se:.1f} points of noise ({n_test} problems)."]
    if abs(off - before) < 2 * se:
        out.append(f"Off-policy SFT on the teacher's solutions did nothing measurable ({before:.1f}% → {off:.1f}%): "
                   "one reading is that imitating text written by a model that thinks differently is a weak signal at this "
                   "size.")
    else:
        out.append(f"Off-policy SFT moved it {off - before:+.1f} points.")
    pk_step, pk = max(curve, key=lambda t: t[1])
    if pk - on > 2 * se and pk_step < curve[-1][0]:
        frac = (pk - before) / max(1e-6, teacher - before)
        out.append(f"On-policy distillation jumped to {pk:.1f}% by step {pk_step}, {frac:.0%} of the way from the "
                   f"student's start to the teacher's {teacher:.1f}%, then lost most of it ({on:.1f}% at the end).")
        k = max(1, len(hist) // 6)
        l0 = sum(h["len"] for h in hist[:k]) / k
        l1 = sum(h["len"] for h in hist[-k:]) / k
        d0 = sum(h["kl"] for h in hist[:k]) / k
        d1 = sum(h["kl"] for h in hist[-k:]) / k
        out.append(f" Over the run the loss goes {d0:.3f} → {d1:.3f} nats per token and answers go {l0:.0f} → "
                   f"{l1:.0f} tokens.")
        if d1 < 0.7 * d0:
            out.append(" So the student keeps getting closer to the teacher token by token while getting worse at "
                       "the maths. One explanation: reverse KL rewards agreeing on <i>every</i> token, and most "
                       "tokens are wording, not reasoning. In practice runs like this keep the best checkpoint or "
                       "stop early.")
    else:
        out.append(f"On-policy distillation ends at {on:.1f}% against the teacher's {teacher:.1f}%.")
    return "".join(out[:1]) + " " + " ".join(out[1:3]) + "".join(out[3:])


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=int, default=2000, help="training problems the teacher solves")
    ap.add_argument("--steps", type=int, default=60, help="on-policy steps (32 problems each)")
    ap.add_argument("--test", type=int, default=300)
    args = ap.parse_args(argv)
    lm.guard()
    title = "<h2>Chapter 12: Synthetic data and distillation</h2>"
    R.set_live_title(title)
    train = load_gsm8k("train")
    random.Random(0).shuffle(train)
    train = train[:args.problems]
    test = load_gsm8k("test")
    random.Random(0).shuffle(test)
    test = test[:args.test]
    tok = lm.tokenizer(lm.INSTRUCT)
    ttok = lm.tokenizer(TEACHER)
    teacher = lm.load(TEACHER)

    print("Teacher: accuracy, then synthetic solutions")
    R.live(R.progress("the teacher sits the test, then writes training solutions", 0.02))
    t_acc, _ = accuracy(teacher, ttok, test)
    sols = lm.sample(teacher, ttok, [lm.chat(ttok, q, SYSTEM) for q, _ in train], n=1, max_new_tokens=320,
                     temperature=0.7, batch_size=128)
    kept = [(q, g[0].text) for (q, key), g in zip(train, sols) if correct(g[0].text, key) and g[0].finished]
    print(f"  teacher {100 * sum(t_acc) / len(test):.1f}% on test; kept {len(kept)} of {len(train)} solutions")
    data = [(tok(lm.chat(tok, q, SYSTEM), add_special_tokens=False).input_ids,
             tok(t + "<|im_end|>", add_special_tokens=False).input_ids) for q, t in kept]

    res = {}
    student = lm.load(lm.INSTRUCT, train=True)
    s0, s0_out = accuracy(student, tok, test)
    res["student, before"] = 100 * sum(s0) / len(test)
    # a wrong student answer, for the disagreement picture before and after
    wrong = next(i for i, c in enumerate(s0) if c == 0)
    before_strip, kl_before = disagreement_strip(student, teacher, tok, s0_out[wrong][0], test[wrong][1], "Student, before")

    print(f"Off-policy: SFT the student on {len(data)} teacher solutions")
    R.live(R.progress("off-policy: fine-tuning on the teacher's solutions", 0.3))
    sft_train(student, tok, data, epochs=1.0, lr=5e-6)
    s1, _ = accuracy(student, tok, test)
    res["off-policy (SFT on teacher solutions)"] = 100 * sum(s1) / len(test)
    del student
    lm.guard()

    print(f"On-policy: {args.steps} steps of reverse-KL distillation on the student's own samples")
    student = lm.load(lm.INSTRUCT, train=True)
    curve = [(0, res["student, before"])]

    def on_step(step, hist):
        if step % max(1, args.steps // 4) == 0 or step == args.steps:
            c, _ = accuracy(student, tok, test)
            curve.append((step, 100 * sum(c) / len(test)))
            print(f"  step {step}: test accuracy {curve[-1][1]:.1f}%")
            R.live(R.progress(f"on-policy distillation, step {step} of {args.steps}", 0.4 + 0.5 * step / args.steps),
                   R.line_chart({"reverse KL per token": [(h["step"], h["kl"]) for h in hist]},
                            "On-policy distillation loss", "step", "nats"))

    hist = on_policy_distill(student, teacher, tok, train, args.steps, on_step=on_step)
    s2, s2_out = accuracy(student, tok, test)
    res["on-policy (reverse KL to the teacher)"] = 100 * sum(s2) / len(test)
    after_strip, kl_after = disagreement_strip(student, teacher, tok, s2_out[wrong][0], test[wrong][1], "Student, after on-policy")
    res["teacher (1.5B)"] = 100 * sum(t_acc) / len(test)
    on_tokens = args.steps * 32
    print("  " + ", ".join(f"{k}: {v:.1f}%" for k, v in res.items()))
    del student, teacher
    lm.guard()

    parts = [
        title,
        R.intro(
            "<b>What this is.</b> Most post-training data is now written by models. The simplest use is "
            "<b>distillation</b>: a bigger, better model (the <i>teacher</i>) passes its skill to a smaller one "
            "(the <i>student</i>). Here: Qwen2.5-1.5B-Instruct teaches Qwen2.5-0.5B-Instruct grade-school maths "
            "(GSM8K), two ways.<br>"
            "• <b>Off-policy</b>: the teacher writes solutions to "
            f"{len(train):,} problems, a checker keeps the {len(kept):,} correct ones, and the student is fine-tuned "
            "on them (chapter 4's SFT). The student imitates text it would never have written itself.<br>"
            "• <b>On-policy</b>: the student writes its own solutions, and the teacher grades <i>every token</i>: "
            "at each position, the KL from the student's next-token distribution to the teacher's. Training "
            "minimises that. The feedback lands exactly on the student's own mistakes, as they happen. "
            "It is RL with a dense reward: the chapter's section 12.3."),
        R.h3("1. Where the teacher disagrees"),
        before_strip,
        after_strip,
        R.scale_legend("teacher agrees", "teacher would have said something else", diverging=False, pos=R.RED),
        R.explain("a held-out problem the student got wrong at the start, solved by the student before and after "
                  "on-policy distillation. Each token is shaded by KL(student ‖ teacher) at that position (hover "
                  "for the number).",
                  strip_story(kl_before, kl_after)),
        R.h3("2. Which works better?"),
        R.bars(list(res.items()), "Held-out GSM8K accuracy (greedy, one attempt)", unit="%", fmt="{:.1f}", width=700,
               colors=[R.MUTED, R.ORANGE, R.BLUE, R.AQUA]),
        R.row(R.line_chart({"on-policy distillation": curve}, "On-policy: held-out accuracy as it trains", "step",
                           "% right", width=460, markers=True),
              R.line_chart({"reverse KL per token": rl.smooth([(h["step"], h["kl"]) for h in hist], 5)},
                           "On-policy: distillation loss", "step", "nats per token", width=460),
              R.line_chart({"tokens per answer": rl.smooth([(h["step"], h["len"]) for h in hist], 5)},
                           "On-policy: length of its own answers", "step", "tokens", width=460)),
        R.explain(
            f"{len(test)} held-out problems. Off-policy trained on {len(data):,} teacher solutions; on-policy saw "
            f"{on_tokens:,} of its own sampled solutions, graded by the teacher.",
            result_story(res, curve, hist, len(test))),
        R.takeaways([
            "Distillation is SFT on a better model's outputs; a checker turns it into rejection sampling with "
            "synthetic data.",
            "Off-policy teaches the student to imitate text it would not write; on-policy grades the text it "
            "does write.",
            "Per-token reverse KL to the teacher is a dense reward: credit assignment for free.",
        ]),
    ]
    return parts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
