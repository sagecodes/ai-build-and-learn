"""Chapter 16: evaluation, and how much the number depends on how you ask.

Part 1, formatting. The same three models (Qwen2.5-0.5B base, 0.5B-Instruct, 1.5B-Instruct)
on the same 300 ARC-Challenge science questions, scored six common ways:

  letter, 0-shot     log-prob of " A" / " B" / ... after "Answer:" (the MMLU-style harness)
  letter, 5-shot     the same, after five solved examples
  cloze              log-prob of each answer's TEXT (length-normalised), no letters shown
  chat, strict       the chat template, the model writes freely; only "Answer: X" counts
  chat, lenient      the same generations; the first standalone A-D letter counts
  chat, 5-shot       chat template with five solved examples as earlier turns

Part 2, contamination. Has a model seen a test set? A blunt but common check (Min-K%
probability): the average log-prob of the k% least likely tokens of each question. Text
the model memorised has few surprising tokens. Compare GSM8K test questions with the same
questions with every number changed: identical wording, unseen digits.

    python -m ch16_evaluation.evaluation          # about 15 minutes
"""

from __future__ import annotations

import argparse
import logging
import random
import re

import torch

import lm
import report as R

log = logging.getLogger(__name__)

MODELS = [("Qwen2.5-0.5B (base)", lm.BASE), ("Qwen2.5-0.5B-Instruct", lm.INSTRUCT),
          ("Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct")]
FORMATS = ["letter, 0-shot", "letter, 5-shot", "cloze", "chat, strict", "chat, lenient", "chat, 5-shot"]


def load_arc(n: int, shots: int = 5):
    from datasets import load_dataset
    d = load_dataset("allenai/ai2_arc", "ARC-Challenge")
    test = [r for r in d["test"] if len(r["choices"]["label"]) == 4 and r["choices"]["label"][0] == "A"]
    random.Random(0).shuffle(test)
    dev = [r for r in d["train"] if len(r["choices"]["label"]) == 4 and r["choices"]["label"][0] == "A"][:shots]
    return test[:n], dev


def mc_text(r, with_answer: bool = False) -> str:
    opts = "\n".join(f"{l}. {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
    s = f"Question: {r['question']}\n{opts}\nAnswer:"
    return s + f" {r['answerKey']}\n\n" if with_answer else s


@torch.no_grad()
def next_token_choice(model, tok, prompts, letters="ABCD"):
    ids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in letters]
    out = []
    for i in range(0, len(prompts), 16):
        enc = tok(prompts[i:i + 16], return_tensors="pt", padding=True, add_special_tokens=False).to(lm.DEVICE)
        logits = model(**enc).logits[:, -1].float()
        out += [letters[int(torch.argmax(logits[b, ids]))] for b in range(logits.shape[0])]
    return out


@torch.no_grad()
def cloze_choice(model, tok, rows):
    """Average per-token log-prob of each answer text after the bare question."""
    preds = []
    for r in rows:
        ctx = tok(f"Question: {r['question']}\nAnswer:", add_special_tokens=False).input_ids
        pairs = [(ctx, tok(" " + t, add_special_tokens=False).input_ids) for t in r["choices"]["text"]]
        ids, attn, cmask = lm.pad_batch(pairs, tok.pad_token_id)
        lp = (lm.token_logprobs(model, ids, attn) * cmask).sum(1) / cmask.sum(1)
        preds.append("ABCD"[int(torch.argmax(lp))])
    return preds


def chat_generate(model, tok, rows, dev=None):
    sys = "Answer the multiple-choice question. End with 'Answer: X' where X is the letter."
    msgs_list = []
    for r in rows:
        msgs = [{"role": "system", "content": sys}]
        for d in dev or []:
            msgs += [{"role": "user", "content": mc_text(d)[:-len("Answer:")].strip()},
                     {"role": "assistant", "content": f"Answer: {d['answerKey']}"}]
        msgs.append({"role": "user", "content": mc_text(r)[:-len("Answer:")].strip()})
        msgs_list.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    out = lm.sample(model, tok, msgs_list, n=1, max_new_tokens=160, temperature=0, batch_size=64)
    return [g[0].text for g in out]


def strict(text):
    m = re.findall(r"Answer:\s*\(?([ABCD])\b", text)
    return m[-1] if m else None


def lenient(text):
    m = re.search(r"\b([ABCD])\b", text)
    return m.group(1) if m else None


# ── contamination ───────────────────────────────────────────────────────────────

def perturb(q: str, rng: random.Random) -> str:
    def sub(m):
        v = int(m.group(0))
        return str(max(1, v + rng.choice([-3, -2, -1, 1, 2, 3]) * max(1, v // 10)))
    return re.sub(r"\b\d+\b", sub, q)


@torch.no_grad()
def min_k(model, tok, texts, k: float = 0.2):
    out = []
    for t in texts:
        ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids.to(lm.DEVICE)
        lp = lm.token_logprobs(model, ids, torch.ones_like(ids))[0, 1:]
        n = max(1, int(k * len(lp)))
        out.append(float(lp.sort().values[:n].mean()))
    return out


def format_story(results: dict) -> str:
    """Section 1's 'what to notice', from {model: {format: accuracy %}}."""
    out = []
    spreads = {m: max(v.values()) - min(v.values()) for m, v in results.items()}
    bests = {m: max(v.values()) for m, v in results.items()}
    gap = max(bests.values()) - min(bests.values())
    if max(spreads.values()) >= gap:
        word = "bigger than" if max(spreads.values()) > 1.5 * gap else "as big as"
        out.append(f"The spread within one model (up to {max(spreads.values()):.0f} points) is {word} the gap "
                   f"between the best and worst model ({gap:.0f} points).")
    logprob = [f for f in next(iter(results.values())) if not f.startswith("chat")]
    for m, v in results.items():
        bf = max(v, key=v.get)
        best_lp = max(v[f] for f in logprob)
        best_chat = max(x for f, x in v.items() if f.startswith("chat"))
        how = ("scores best by reading its log-probs" if best_lp > best_chat + 3 else
               "scores best by letting it write" if best_chat > best_lp + 3 else
               "scores about the same through log-probs and through writing")
        out.append(f"{R.esc(m)} {how} (top: {bf}, {v[bf]:.0f}%).")
    for m, v in results.items():
        if "chat, strict" in v and "chat, lenient" in v and v["chat, lenient"] - v["chat, strict"] > 20:
            out.append(f"Strict vs lenient parsing alone moves {R.esc(m)} from {v['chat, strict']:.0f}% to "
                       f"{v['chat, lenient']:.0f}% on the <i>same generations</i>.")
            break
    out.append("This is why the chapter treats external comparisons with suspicion unless the exact prompt and "
               "parser are fixed.")
    return " ".join(out)


def contam_story(contam: dict) -> str:
    """Part 2's verdict from the measured numbers: the real gap against the control gap."""
    out = []
    for name, (a, b, c, h, hc) in contam.items():
        out.append(f"{name}: the original beats its changed twin on {h:.0%} of questions, and a changed question "
                   f"beats its twice-changed twin on {hc:.0%}.")
    excess = [h - hc for (_, _, _, h, hc) in contam.values()]
    if min(excess) > 0.15:
        out.append("The originals are favoured well beyond what unusual numbers explain: these models have very "
                   "likely seen GSM8K's test questions, or text very close to them, in training. Their GSM8K "
                   "scores (chapter 7 uses them) partly measure memory.")
    elif max(excess) > 0.15:
        out.append("One model favours the originals well beyond the control and the other does not: a reason to "
                   "distrust that model's score on this benchmark.")
    elif min(excess) > 0.05:
        out.append(f"So most of the original's advantage is just its more ordinary numbers, but not all: an excess of "
                   f"{100 * min(excess):.0f} to {100 * max(excess):.0f} points remains beyond the control. "
                   "That is weak evidence that these models saw GSM8K-like text (or the questions themselves) in "
                   "training.")
    else:
        out.append("The two rates are close, so most of the original's advantage is just its more ordinary "
                   "numbers: no clear sign of memorisation from this probe.")
    out.append("The probe is a statistical hint, not a proof; labs rely on decontaminated, held-back test sets.")
    return " ".join(out)


def dots(results: dict, title: str) -> str:
    """One row per model, one dot per format."""
    W, L, Rr = 760, 190, 30
    rows = list(results)
    H = 46 + 34 * len(rows)
    lo, hi = 0, 100
    sx = lambda v: L + (v - lo) / (hi - lo) * (W - L - Rr)  # noqa: E731
    g = [f'<rect width="{W}" height="{H}" rx="6" fill="{R.SURFACE}"/>']
    for v in range(0, 101, 25):
        g.append(f'<line x1="{sx(v)}" x2="{sx(v)}" y1="14" y2="{H - 26}" stroke="{R.GRID}"/>'
                 f'<text x="{sx(v)}" y="{H - 10}" fill="{R.MUTED}" font-size="11" text-anchor="middle">{v}%</text>')
    g.append(f'<line x1="{sx(25)}" x2="{sx(25)}" y1="14" y2="{H - 26}" stroke="{R.INK2}" stroke-dasharray="3 3"/>'
             f'<text x="{sx(25) + 4}" y="24" fill="{R.INK2}" font-size="11">chance</text>')
    cols = dict(zip(FORMATS, R.SERIES))
    for i, name in enumerate(rows):
        y = 40 + 34 * i
        vals = results[name]
        g.append(f'<text x="{L - 10}" y="{y + 4}" fill="{R.INK}" font-size="12" text-anchor="end">{R.esc(name)}</text>')
        xs = [sx(v) for v in vals.values()]
        g.append(f'<line x1="{min(xs)}" x2="{max(xs)}" y1="{y}" y2="{y}" stroke="{R.AXIS}" stroke-width="6" stroke-linecap="round"/>')
        for f, v in vals.items():
            g.append(f'<circle cx="{sx(v):.1f}" cy="{y}" r="6" fill="{cols[f]}" stroke="{R.SURFACE}" stroke-width="2">'
                     f'<title>{R.esc(name)}, {R.esc(f)}: {v:.1f}%</title></circle>')
    legend = "".join(f'<span style="margin-right:12px;font-size:12px;color:{R.INK2}"><span style="color:{c}">●</span> '
                     f"{R.esc(f)}</span>" for f, c in cols.items())
    return (f'<div style="margin:6px 0"><div style="font-weight:600;margin:0 0 4px 2px">{R.esc(title)}</div>'
            f'<svg width="{W}" height="{H}" style="max-width:100%">{"".join(g)}</svg><div>{legend}</div></div>')


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--contam", type=int, default=300)
    args = ap.parse_args(argv)
    lm.guard()
    title = "<h2>Chapter 16: Evaluation</h2>"
    R.set_live_title(title)
    rows, dev = load_arc(args.n)
    keys = [r["answerKey"] for r in rows]
    shots = "".join(mc_text(d, True) for d in dev)
    results, examples = {}, {}
    for k, (name, repo) in enumerate(MODELS):
        print(f"{name}")
        R.live(R.progress(f"Part 1: {name}", k / (len(MODELS) + 1)))
        tok = lm.tokenizer(repo)
        model = lm.load(repo)
        preds = {
            "letter, 0-shot": next_token_choice(model, tok, [mc_text(r) for r in rows]),
            "letter, 5-shot": next_token_choice(model, tok, [shots + mc_text(r) for r in rows]),
            "cloze": cloze_choice(model, tok, rows),
        }
        gens = chat_generate(model, tok, rows)
        preds["chat, strict"] = [strict(t) for t in gens]
        preds["chat, lenient"] = [lenient(t) for t in gens]
        preds["chat, 5-shot"] = [strict(t) for t in chat_generate(model, tok, rows, dev)]
        results[name] = {f: 100 * sum(p == y for p, y in zip(preds[f], keys)) / len(keys) for f in FORMATS}
        examples[name] = gens[:3]
        print("  " + ", ".join(f"{f}: {v:.1f}%" for f, v in results[name].items()))
        del model
        lm.guard()

    # Part 2: contamination probe on GSM8K, with the base model and the instruct model.
    from ch07_rlvr.rlvr import load_gsm8k
    test = [q for q, _ in load_gsm8k("test")]
    random.Random(1).shuffle(test)
    qs = test[:args.contam]
    rng = random.Random(2)
    pert = [perturb(q, rng) for q in qs]
    # Control: a once-perturbed question is already unseen, so perturbing it again measures the
    # penalty for unusual numbers alone. Memorisation shows up as the first gap beating the second.
    pert2 = [perturb(q, rng) for q in pert]
    contam = {}
    for name, repo in MODELS[:2]:
        R.live(R.progress(f"Part 2: contamination probe, {name}", 0.85))
        tok = lm.tokenizer(repo)
        model = lm.load(repo)
        a, b, c = min_k(model, tok, qs), min_k(model, tok, pert), min_k(model, tok, pert2)
        higher = sum(x > y for x, y in zip(a, b)) / len(a)
        higher_ctrl = sum(x > y for x, y in zip(b, c)) / len(b)
        contam[name] = (sum(a) / len(a), sum(b) / len(b), sum(c) / len(c), higher, higher_ctrl)
        print(f"  {name}: Min-20% log-prob original {contam[name][0]:.2f}, changed once {contam[name][1]:.2f}, "
              f"twice {contam[name][2]:.2f}; original beats once {higher:.0%}, once beats twice {higher_ctrl:.0%}")
        del model
        lm.guard()

    rank_by = {f: sorted(results, key=lambda m: -results[m][f]) for f in FORMATS}
    spread = {m: max(v.values()) - min(v.values()) for m, v in results.items()}
    table = [[R.esc(m)] + [f"{results[m][f]:.0f}%" for f in FORMATS] + [f"{spread[m]:.0f} pts"] for m in results]
    ex_cards = [R.chat_card(rows[0]["question"], examples[m][0], title=m, width=480,
                            meta=f"key {keys[0]} · strict reads {strict(examples[m][0])} · lenient reads {lenient(examples[m][0])}")
                for m in results]
    parts = [
        title,
        R.intro(
            "<b>What this is.</b> A benchmark score is a measurement of a model <i>and</i> of the way it was asked. "
            "Same models, same 300 science questions (ARC-Challenge, 4 options, 25% by chance), six standard ways of "
            "asking and scoring. Then a quick test for the other big caveat the chapter raises: has the model already "
            "seen the test?"),
        R.h3("1. One model, six scores"),
        dots(results, "ARC-Challenge accuracy by evaluation format"),
        R.table(["model"] + FORMATS + ["spread"], table),
        R.explain(
            "each row is a model, each dot a format. The grey bar spans that model's best and worst format.",
            format_story(results)),
        R.slider(ex_cards, list(results), "The same question, answered in the chat format", interval_ms=2500),
        R.h3("2. Has it seen the test?"),
        R.table(["model", "Min-20% log-prob, GSM8K test question", "numbers changed once", "changed twice",
                 "original beats once", "once beats twice (control)"],
                [[m, f"{a:.2f}", f"{b:.2f}", f"{c:.2f}", f"{h:.0%}", f"{hc:.0%}"]
                 for m, (a, b, c, h, hc) in contam.items()],
                caption=f"{args.contam} GSM8K test questions; higher (closer to 0) = less surprising to the model"),
        R.explain(
            "Min-K% takes the 20% least likely tokens of a question and averages their log-probs. A memorised text "
            "has few surprises. Changing every number keeps the wording and makes the exact string new. New "
            "numbers are also just less common numbers, so the control changes them a <i>second</i> time: a "
            "once-changed question is already unseen, so that gap is the price of odd numbers alone.",
            contam_story(contam)),
        R.takeaways([
            "A score is a property of model + prompt + parser. Change any of them and the number moves.",
            "A base model can score near zero in a chat format it was never taught, and well above chance through "
            "log-probs: comparing models on one format can favour one side.",
            "Contamination checks are statistical hints, not proofs; private, fresh test sets are the real fix.",
        ]),
    ]
    return parts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
