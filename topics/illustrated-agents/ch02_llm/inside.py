"""Chapter 2: the agent's brain, opened up.

The agent in every other chapter only ever sees text in and text out. This chapter loads a
small open base model (Qwen3-0.6B-Base, on CPU) and looks at what happens in between:

  1. tokenization       text becomes token ids, and some text costs far more tokens than other
  2. one token at a time the next-token distribution at every step of a generation
  3. sampling           temperature and top-p reshape that distribution
  4. attention          which earlier tokens the model looks at to answer
  5. the logit lens     what each layer would predict if it were the last one
  6. the KV cache       why generating the 200th token is not 200x slower than the 1st

    python -m ch02_llm.inside
    flyte run pipeline.py ch02_llm
"""

from __future__ import annotations

import argparse
import math
import statistics
import time

import report as R

MODEL_ID = "Qwen/Qwen3-0.6B-Base"

TOKEN_SAMPLES = [
    ("English", "The robot picked up the red key and walked to the door."),
    ("Code", "def move(direction: str, steps: int = 1) -> str:\n    return world.move(direction, steps)"),
    ("Numbers", "3.14159265358979 and 1,234,567,890"),
    ("Japanese", "ロボットは赤い鍵を拾ってドアまで歩いた。"),
    ("Emoji", "🤖🔑🚪🏁 done ✅"),
    ("URL", "https://www.oreilly.com/library/view/an-illustrated-guide/9798341662681/"),
]
STORY = "Once upon a time, a small robot"
RECALL = ("Alice put the key in the red box. Bob put the coin in the blue box. "
          "Carol put the ring in the green box. The coin is in the")
TEMPS = [0.3, 0.7, 1.0, 1.5]
FACT = "The capital of France is"
N_SAMPLES = 8


def _load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(max(1, torch.get_num_threads()))
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    # eager attention: the fused kernels never materialise the attention weights we want to draw
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    return tok, model


def _show(tok, ids) -> list[str]:
    return [tok.decode([i]) for i in ids]


# ── 1. tokenization ─────────────────────────────────────────────────────────────

def tokenization(tok) -> list[str]:
    parts = [R.h3("1. Text becomes tokens")]
    parts.append(R.explain(
        how="Each chip is one token; alternating shades show where one ends and the next begins. Hover for the "
            "token id. The model never sees letters, only these ids."))
    rows, bars_ = [], []
    for name, s in TOKEN_SAMPLES:
        ids = tok(s, add_special_tokens=False)["input_ids"]
        toks = _show(tok, ids)
        cols = [R._mix(R.BLUE if i % 2 == 0 else R.ORANGE, 0.35) for i in range(len(ids))]
        parts.append(R.tokens(toks, colors=cols, tips=[f"id {i}" for i in ids],
                              label=f"{name}: {len(s)} characters → {len(ids)} tokens"))
        rows.append((name, len(s) / len(ids)))
    bars_ = R.bars(sorted(rows, key=lambda r: -r[1]), "characters per token (higher = cheaper text)", fmt="{:.1f}")
    best, worst = max(rows, key=lambda r: r[1]), min(rows, key=lambda r: r[1])
    parts.append(bars_)
    parts.append(R.explain(notice=f"{best[0]} packs {best[1]:.1f} characters into each token; {worst[0]} only "
                                  f"{worst[1]:.1f}. Context windows, prices and speed are all counted in tokens, "
                                  "so the same idea costs an agent very different amounts depending on how it is written."))
    return parts


# ── 2 + 3. generation and sampling ─────────────────────────────────────────────

def generation(tok, model) -> tuple[list[str], dict]:
    import torch
    parts = [R.h3("2. One token at a time")]
    ids = tok(STORY, return_tensors="pt")["input_ids"]
    steps = []
    with torch.no_grad():
        for _ in range(24):
            logits = model(ids).logits[0, -1]
            p = torch.softmax(logits, -1)
            top = torch.topk(p, 6)
            ent = float(-(p * torch.log(p.clamp_min(1e-12))).sum())
            nxt = int(top.indices[0])
            steps.append({"tok": tok.decode([nxt]), "p": float(top.values[0]), "entropy": ent,
                          "logits": logits.clone(),
                          "top": [(tok.decode([int(i)]), float(v)) for i, v in zip(top.indices, top.values)]})
            ids = torch.cat([ids, torch.tensor([[nxt]])], 1)
    gen = [s["tok"] for s in steps]
    parts.append(R.explain(
        how=f"The prompt was <code>{R.esc(STORY)}</code>. At every step the model scores every one of its "
            f"{model.config.vocab_size:,} tokens; here we always take the top one (greedy). Each generated token is "
            "shaded by how sure the model was (its probability); hover for the runners-up."))
    parts.append(R.tokens(gen, [s["p"] for s in steps], vmax=1.0, diverging=False, fmt="p = {:.2f}",
                          tips=[" · ".join(f"{t!r} {v:.2f}" for t, v in s["top"]) for s in steps],
                          label="greedy continuation, shaded by the probability of the chosen token"))
    parts.append(R.scale_legend("unsure", "certain", diverging=False))
    frames, caps = [], []
    for i, s in enumerate(steps):
        frames.append(R.bars([(repr(t), v) for t, v in s["top"]], f"after “…{R.esc(''.join(gen[max(0, i - 6):i]))}”",
                             fmt="{:.2f}", colors=[R.GREEN] + [R.BLUE] * 5))
        caps.append(f"step {i + 1}: picked {s['tok']!r} (p = {s['p']:.2f}, entropy {s['entropy']:.2f} nats)")
    parts.append(R.slider(frames, caps, title="the top-6 candidates at each step", interval_ms=700))
    sure = sum(s["p"] > 0.5 for s in steps)
    parts.append(R.explain(notice=f"{sure} of {len(steps)} tokens had a single candidate above 50%; the rest were "
                                  "real choices. Those forks are where sampling settings matter, and where two runs of "
                                  "the same agent start to diverge."))

    # 3. sampling: reshape the most uncertain step's distribution
    parts.append(R.h3("3. Temperature and top-p reshape the choice"))
    fork = max(steps[:16], key=lambda s: s["entropy"])
    i_fork = steps.index(fork)
    cols = []
    stats = {}
    for T in TEMPS:
        p = torch.softmax(fork["logits"] / T, -1)
        top = torch.topk(p, 8)
        srt = torch.sort(p, descending=True).values
        nucleus = int((torch.cumsum(srt, 0) < 0.9).sum()) + 1
        ent = float(-(p * torch.log(p.clamp_min(1e-12))).sum())
        stats[T] = {"top1": float(top.values[0]), "nucleus": nucleus, "entropy": ent}
        cols.append(R.bars([(repr(tok.decode([int(i)])), float(v)) for i, v in zip(top.indices, top.values)],
                           f"T = {T}: top token {float(top.values[0]):.0%}, top-p 0.9 keeps {nucleus} tokens",
                           fmt="{:.2f}", width=300))
    parts.append(R.explain(
        how=f"The most uncertain step above (step {i_fork + 1}, after “…{R.esc(''.join(gen[max(0, i_fork - 6):i_fork]))}”), "
            "with its logits divided by the temperature T before the softmax. Top-p 0.9 keeps the smallest set of "
            "tokens whose probabilities add up to 90%; sampling only ever picks from that set."))
    parts.append(R.row(*cols))
    # what that does to whole continuations: an open prompt vs a factual one
    samples = {}
    torch.manual_seed(0)
    with torch.no_grad():
        for name, prompt in (("story", STORY), ("fact", FACT)):
            enc = tok(prompt, return_tensors="pt")
            for T in TEMPS:
                out = model.generate(**enc, do_sample=True, temperature=T, top_p=1.0, max_new_tokens=8,
                                     num_return_sequences=N_SAMPLES, pad_token_id=tok.eos_token_id)
                samples[name, T] = [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                                    for o in out]

    def first_word(s: str) -> str:
        return (s.strip().split() or [""])[0].strip(".,;:!?")

    distinct = {k: len({first_word(x) for x in v}) for k, v in samples.items()}
    rows = [[f"T = {T}"] + [f"{distinct[n, T]} of {N_SAMPLES}<br><span style='color:{R.MUTED}'>"
                            + R.esc(" | ".join(samples[n, T][:4])) + "</span>" for n in ("story", "fact")]
            for T in TEMPS]
    parts.append(R.table(["temperature", f"“{STORY}…”: distinct first words",
                          f"“{FACT}…”: distinct first words"], rows,
                         caption=f"{N_SAMPLES} samples of 8 tokens per cell; the first four shown"))
    lo, hi = TEMPS[0], TEMPS[-1]
    parts.append(R.explain(notice=f"On the open story prompt, {N_SAMPLES} samples started with {distinct['story', lo]} "
                                  f"different words at T = {lo} and {distinct['story', hi]} at T = {hi}. On the factual "
                                  f"prompt: {distinct['fact', lo]} at T = {lo} and {distinct['fact', hi]} at T = {hi}. "
                                  "Where the model is sure, low temperature makes it repeatable; high temperature "
                                  "spends probability on the long tail. Agents usually run cool: a tool call has to be "
                                  "valid JSON, not creative."))
    return parts, {"sure": sure, "steps": len(steps), "stats": stats}


# ── 4 + 5. attention and the logit lens ─────────────────────────────────────────

def attention_and_lens(tok, model) -> tuple[list[str], dict]:
    import torch
    parts = [R.h3("4. Attention: where the model looks to answer")]
    enc = tok(RECALL, return_tensors="pt")
    with torch.no_grad():
        out = model(**enc, output_attentions=True, output_hidden_states=True)
    ids = enc["input_ids"][0].tolist()
    toks = _show(tok, ids)
    p = torch.softmax(out.logits[0, -1], -1)
    answer_id = int(p.argmax())
    answer = tok.decode([answer_id])
    n_layers = len(out.attentions)
    picks = [n_layers // 2, n_layers - 4, n_layers - 1]
    views = []
    tops = {}
    for L in picks:
        att = out.attentions[L][0, :, -1, :].mean(0)  # average over heads, from the last position
        att[0] = 0.0                                  # the first token is an attention sink; hide it
        vals = att.tolist()
        tops[L] = [toks[i] for i in sorted(range(len(vals)), key=lambda i: -vals[i])[:3]]
        views.append(R.tokens(toks, vals, diverging=False, pos=R.YELLOW, fmt="{:.3f}",
                              label=f"layer {L + 1} of {n_layers}: attention from the last token, averaged over heads"))
    parts.append(R.explain(
        how=f"The prompt ends “…The coin is in the”, and the model answers <b>{R.esc(answer)!s}</b> "
            f"(p = {float(p[answer_id]):.2f}). Each prompt token is shaded by how much attention the last position "
            "pays to it. (The very first token soaks up attention in every model, an 'attention sink', so it is "
            "left unshaded.)"))
    parts += views
    # every layer at once: rows = layers, columns = prompt tokens
    grid = []
    for L in range(n_layers):
        att = out.attentions[L][0, :, -1, :].mean(0)
        att[0] = 0.0
        m = float(att.max()) or 1.0
        grid.append([float(v) / m for v in att])
    parts.append(R.heatmap([f"layer {L + 1}" for L in range(n_layers)], [t.strip() or "·" for t in toks], grid,
                           title="attention from the last token, every layer (each row scaled to its own maximum)",
                           fmt="", color=R.YELLOW, low=R.SURFACE, cell=26))
    parts.append(R.explain(notice="Top-3 attended tokens per layer: " + "; ".join(
        f"layer {L + 1}: {', '.join(repr(t) for t in tops[L])}" for L in picks)
        + ". Attention is how a fact planted earlier in the context (the tool result, the user's request) reaches "
          "the token being written now: it is the agent's short-term memory at the lowest level."))

    parts.append(R.h3("5. The logit lens: the answer forming layer by layer"))
    norm, head = model.model.norm, model.lm_head
    rows, series = [], []
    targets = {t: tok(t, add_special_tokens=False)["input_ids"][0] for t in (" blue", " red", " green")}
    with torch.no_grad():
        for L, h in enumerate(out.hidden_states[1:], start=1):
            q = torch.softmax(head(norm(h[0, -1])), -1)
            top_id = int(q.argmax())
            rows.append([L, R.esc(repr(tok.decode([top_id]))), f"{float(q[top_id]):.2f}"]
                        + [f"{float(q[i]):.3f}" for i in targets.values()])
            series.append((L, {t: float(q[i]) for t, i in targets.items()}))
    lines = {t.strip(): [(L, d[t]) for L, d in series] for t in targets}
    parts.append(R.explain(
        how="Each layer's hidden state at the last position is pushed straight through the model's final norm and "
            "output head, as if that layer were the last. Early layers have no idea; somewhere in the stack the "
            "right box colour takes over."))
    first = next((L for L, d in series if max(d, key=d.get) == " blue" and d[" blue"] > 0.3), None)
    parts.append(R.row(
        R.line_chart(lines, "probability of each box colour, read out after every layer", "layer", "probability",
                     colors={"blue": R.BLUE, "red": R.RED, "green": R.GREEN}, ylim=(0, 1)),
        R.table(["layer", "top token", "p", "p(blue)", "p(red)", "p(green)"], rows[-12:],
                caption="the last 12 layers")))
    parts.append(R.explain(notice=(f"'blue' first leads with more than 30% at layer {first} of {n_layers}." if first
                                   else "'blue' never leads with more than 30% before the last layer.")
                           + " Everything before that is the model working out <i>which</i> box: the agent's answer "
                             "is computed, not looked up."))
    return parts, {"answer": answer, "first": first, "layers": n_layers}


# ── 6. the KV cache ─────────────────────────────────────────────────────────────

def kv_cache(tok, model, n: int = 96) -> tuple[list[str], dict]:
    import torch
    parts = [R.h3("6. The KV cache: why long generations stay fast")]
    base = tok(STORY, return_tensors="pt")["input_ids"]
    series, totals = {}, {}
    with torch.no_grad():
        for use_cache in (True, False):
            ids, past, times = base, None, []
            for i in range(n):
                t0 = time.perf_counter()
                if use_cache:
                    out = model(ids if past is None else ids[:, -1:], past_key_values=past, use_cache=True)
                    past = out.past_key_values
                else:
                    out = model(ids, use_cache=False)
                nxt = out.logits[0, -1].argmax().view(1, 1)
                ids = torch.cat([ids, nxt], 1)
                times.append((time.perf_counter() - t0) * 1000)
            key = "with cache" if use_cache else "no cache"
            series[key] = [(i + 1, t) for i, t in enumerate(times)]
            totals[key] = sum(times) / 1000
    late = {k: statistics.mean(t for _, t in v[-10:]) for k, v in series.items()}
    parts.append(R.explain(
        how="Each new token needs the keys and values of every earlier token. Without a cache the model "
            "recomputes them all, every step; with one it computes only the newest token's and reuses the rest. "
            f"Measured on this pod's CPU, generating {n} tokens greedily."))
    parts.append(R.line_chart(series, "time to produce each token", "token position", "milliseconds",
                              colors={"with cache": R.GREEN, "no cache": R.RED}))
    parts.append(R.explain(notice=f"The last 10 tokens took {late['no cache']:.0f} ms each without a cache and "
                                  f"{late['with cache']:.0f} ms with one; the whole run {totals['no cache']:.1f}s vs "
                                  f"{totals['with cache']:.1f}s. An agent's context only grows (every tool result is "
                                  "appended), which is why servers like vLLM keep this cache and even share it "
                                  "between requests that start with the same prompt."))
    return parts, {"late": late, "totals": totals}


def main(argv: list[str] | None = None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv-tokens", type=int, default=96)
    a = ap.parse_args(argv or [])
    R.live(R.progress(f"loading {MODEL_ID} on CPU", 0.05))
    tok, model = _load()
    parts = [R.intro(
        f"Every agent in this book is an LLM in a loop, and the LLM is a black box that turns text into text. "
        f"This chapter opens one: <b>{MODEL_ID}</b>, a 0.6-billion-parameter open base model with "
        f"{model.config.num_hidden_layers} layers, small enough to take apart on a CPU. The mechanics are the same "
        "ones Qwen4 runs when it drives the agents in the other chapters, just at a size we can watch.")]
    parts += tokenization(tok)
    R.live(*parts, R.progress("generating token by token", 0.3))
    p2, g = generation(tok, model)
    parts += p2
    R.live(*parts, R.progress("attention and the logit lens", 0.6))
    p3, a3 = attention_and_lens(tok, model)
    parts += p3
    R.live(*parts, R.progress("timing the KV cache", 0.8))
    p4, kv = kv_cache(tok, model, a.kv_tokens)
    parts += p4
    lo, hi = TEMPS[0], TEMPS[-1]
    parts.append(R.takeaways([
        f"An LLM never sees text, only token ids, and text types differ a lot in how many tokens they cost.",
        f"It writes one token at a time from a probability distribution: {g['sure']} of {g['steps']} greedy steps "
        "here had one clear favourite, the rest were genuine forks.",
        f"Temperature reshapes that distribution: the top candidate went from {g['stats'][lo]['top1']:.0%} at T = {lo} "
        f"to {g['stats'][hi]['top1']:.0%} at T = {hi} on the same step.",
        f"Attention carries earlier context to the current token; the answer ({R.esc(a3['answer'])}) "
        + (f"emerges around layer {a3['first']} of {a3['layers']}." if a3["first"] else "only settles at the last layer."),
        f"The KV cache keeps later tokens cheap: {kv['late']['with cache']:.0f} ms vs {kv['late']['no cache']:.0f} ms "
        "per token by the end of the run.",
    ]))
    return parts


if __name__ == "__main__":
    import pathlib
    import sys
    out = main(sys.argv[1:])
    pathlib.Path("ch02_smoke.html").write_text(R.STYLE + "".join(out))
    print("wrote ch02_smoke.html")
