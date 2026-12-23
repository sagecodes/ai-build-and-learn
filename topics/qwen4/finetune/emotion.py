"""Emotion classification: a task where fine-tuning beats prompting, and visibly.

`dair-ai/emotion` labels 20k English tweets with one of six emotions. A 56B model already
knows what sadness and joy are; what it can't know from a prompt is where THIS dataset draws
its lines. Zero-shot, base Qwen4 files "i feel so loved" under joy (the dataset says love)
and most low-key sad tweets under joy or anger. Measured before building this: 59% zero-shot
on 300 test tweets. A fine-tuned ModernBERT (../../workshops, bert-fine-tuning-emotion) gets
~93%, so the ceiling is known.

Contestants, all thinking off, greedy, same prompt:

    base · zero-shot   the instruction and the tweet
    base · few-shot    the same plus two labelled examples per class (12 in all): can a
                       prompt teach the conventions? (the usual first thing to try)
    lora · zero-shot   the fine-tuned adapter, instruction and tweet only

Data comes straight from the dataset (no teacher): the training target is the label word.
"""

from __future__ import annotations

import asyncio
import collections
import json
import random
import time

import flyte
from flyte.io import File

import report as R
from config import SERVED_NAME, VLLM_URL, client_env
from mathdata import wait_ready
from server_control import start_server

LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
REPO = "dair-ai/emotion"
EMOTION_NAME = "qwen4-35b-a3b-emotion"  # served name of the adapter
INSTRUCTION = (f"Classify the emotion of this tweet as exactly one of: {', '.join(LABELS)}.\n"
               f"Reply with the label only.")
# The chat app wraps what you type in this, so the adapter sees what it was trained on.
CHAT_TEMPLATE = INSTRUCTION + "\n\nTweet: {text}"

emotion_env = client_env.clone_with(name="qwen4-ft-emotion")


def prompt(text: str, shots: list[dict] | None = None) -> str:
    ex = ""
    if shots:
        ex = "\n\nExamples:\n" + "\n".join(f"Tweet: {s['text']}\nLabel: {LABELS[s['label']]}" for s in shots)
    return f"{INSTRUCTION}{ex}\n\nTweet: {text}"


def load_split(split: str) -> list[dict]:
    """The dataset's parquet files (the client image has pyarrow, not `datasets`)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, f"split/{split}-00000-of-00001.parquet", repo_type="dataset")
    return pq.read_table(path).to_pylist()


def few_shots(seed: int = 0, per_label: int = 2) -> list[dict]:
    """Two training tweets per class, shuffled, for the few-shot baseline."""
    train = load_split("train")
    rng = random.Random(seed)
    shots = []
    for li in range(len(LABELS)):
        shots += rng.sample([r for r in train if r["label"] == li], per_label)
    rng.shuffle(shots)
    return shots


def parse(out: str) -> str:
    o = out.strip().lower().strip(" .!*`\"'")
    if o in LABELS:
        return o
    hits = [l for l in LABELS if l in o]
    return min(hits, key=o.index) if hits else "?"  # first label mentioned


async def classify(model: str, prompts: list[str], concurrency: int = 32, on_done=None) -> list[str]:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=f"{VLLM_URL}/v1", api_key="x", timeout=120)
    sem = asyncio.Semaphore(concurrency)
    done = 0

    async def one(p: str) -> str:
        nonlocal done
        async with sem:
            for attempt in range(3):
                try:
                    r = await client.chat.completions.create(
                        model=model, max_tokens=8, temperature=0.0,
                        messages=[{"role": "user", "content": p}],
                        extra_body={"chat_template_kwargs": {"reasoning_effort": "off"}})
                    out = r.choices[0].message.content or ""
                    break
                except Exception:
                    if attempt == 2:
                        out = ""
                    await asyncio.sleep(2)
        done += 1
        if on_done:
            on_done(done)
        return out

    return await asyncio.gather(*[one(p) for p in prompts])


# ── 1. data ────────────────────────────────────────────────────────────────────

@emotion_env.task(report=True, cache="auto")
async def emotion_data(n_train: int = 4000, seed: int = 0) -> File:
    """n_train labelled tweets from the train split, as {prompt, solution} rows."""
    R.set_live_title("<h2>Step 1: the training set is the dataset itself</h2>")
    train = load_split("train")
    rows = random.Random(seed).sample(train, min(n_train, len(train)))
    path = "/tmp/emotion_train.jsonl"
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps({"prompt": prompt(r["text"]), "solution": LABELS[r["label"]],
                                "text": r["text"], "label": LABELS[r["label"]]}) + "\n")
    dist = collections.Counter(LABELS[r["label"]] for r in rows)
    cards = "".join(R.chat_card(prompt(r["text"]), LABELS[r["label"]], title=f"label: {LABELS[r['label']]}",
                                width=420)
                    for r in random.Random(1).sample(rows, 3))
    R.live(
        R.intro(f"<b>{len(rows):,}</b> tweets from the {len(train):,}-tweet train split of "
                f"<code>{REPO}</code>, each turned into one chat turn: the instruction and the tweet "
                f"in, the label word out. No teacher, no generation: the labels are what the dataset's "
                f"annotators decided, and that is the thing a prompt can't convey."),
        R.bars([(l, dist[l] / len(rows)) for l in LABELS], "label distribution (kept as is)",
               fmt="{:.0%}"),
        R.explain(how="Each card is one training example exactly as the model sees it.",
                  notice="The classes are imbalanced (joy and sadness dominate), as in the test set. "
                         "The model learns that prior too, which is part of matching the annotators."),
        R.row(cards),
    )
    return await File.from_local(path)


# ── 2. scoring ─────────────────────────────────────────────────────────────────

def _score(preds: list[str], gold: list[str]) -> dict:
    acc = sum(p == g for p, g in zip(preds, gold)) / len(gold)
    f1s = {}
    for l in LABELS:
        tp = sum(p == l and g == l for p, g in zip(preds, gold))
        fp = sum(p == l and g != l for p, g in zip(preds, gold))
        fn = sum(p != l and g == l for p, g in zip(preds, gold))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s[l] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"acc": acc, "macro_f1": sum(f1s.values()) / len(f1s), "f1": f1s,
            "unparsed": sum(p == "?" for p in preds)}


def _confusion(preds: list[str], gold: list[str], title: str) -> str:
    """Row = true label, column = prediction, cell = share of that row; the diagonal is right."""
    cols = LABELS + ["?"]
    rows = []
    for g in LABELS:
        idx = [i for i, x in enumerate(gold) if x == g]
        cells = [f"<b>{g}</b> ({len(idx)})"]
        for c in cols:
            frac = sum(preds[i] == c for i in idx) / len(idx) if idx else 0.0
            col = R.BLUE if c == g else R.RED
            cells.append(f'<div style="background:{R.shade(frac, 1.0, diverging=False, pos=col)};'
                         f'padding:2px 6px;text-align:right">{frac:.0%}</div>' if frac else "")
        rows.append(cells)
    return R.table(["true \\ predicted", *cols], rows, caption=title)


async def _run(contestants: list[tuple[str, str, list[dict] | None]], tests: list[dict],
               concurrency: int) -> dict[str, list[str]]:
    out = {}
    for ci, (label, model, shots) in enumerate(contestants):
        t0 = time.time()

        def tick(k, label=label, ci=ci, t0=t0):
            if k % 100 == 0 or k == len(tests):
                R.live(R.progress(f"{label}: {k}/{len(tests)} ({time.time() - t0:.0f}s)",
                                  (ci + k / len(tests)) / len(contestants)))

        raw = await classify(model, [prompt(t["text"], shots) for t in tests], concurrency, tick)
        out[label] = [parse(r) for r in raw]
    return out


def _tests(n: int) -> list[dict]:
    rows = load_split("test")
    return rows if n >= len(rows) else random.Random(0).sample(rows, n)


@emotion_env.task(report=True, cache="auto")
async def eval_emotion_base(n: int = 2000, concurrency: int = 32) -> File:
    """Base model zero-shot and few-shot on the test split, while it's served (before training)."""
    R.set_live_title(f"<h2>Baseline: base Qwen4 on {n} test tweets</h2>")
    await start_server()
    await wait_ready(VLLM_URL)
    tests = _tests(n)
    gold = [LABELS[t["label"]] for t in tests]
    preds = await _run([("base · zero-shot", SERVED_NAME, None),
                        ("base · few-shot", SERVED_NAME, few_shots())], tests, concurrency)
    s = {k: _score(v, gold) for k, v in preds.items()}
    R.live(R.table(["", *s], [["accuracy", *[f"{v['acc']:.1%}" for v in s.values()]],
                              ["macro F1", *[f"{v['macro_f1']:.3f}" for v in s.values()]]]))
    path = "/tmp/emotion_baseline.json"
    json.dump(preds, open(path, "w"))
    return await File.from_local(path)


@emotion_env.task(report=True)
async def evaluate_emotion(n: int = 2000, model: str = EMOTION_NAME, baseline: File | None = None,
                           concurrency: int = 32) -> str:
    """The fine-tuned adapter zero-shot, against the base model zero- and few-shot."""
    R.set_live_title(f"<h2>Did the fine-tune work? {n} held-out tweets</h2>")
    await start_server()
    R.live(R.progress("waiting for the vLLM server", 0.0))
    await wait_ready(VLLM_URL)
    tests = _tests(n)
    gold = [LABELS[t["label"]] for t in tests]
    if baseline is not None:
        preds = json.load(open(await baseline.download()))
    else:  # standalone: the base model is served next to the adapter
        preds = await _run([("base · zero-shot", SERVED_NAME, None),
                            ("base · few-shot", SERVED_NAME, few_shots())], tests, concurrency)
    preds.update(await _run([("lora · zero-shot", model, None)], tests, concurrency))

    s = {k: _score(v, gold) for k, v in preds.items()}
    labels = list(preds)
    zero, few, student = labels
    fixed = [i for i in range(len(tests)) if preds[student][i] == gold[i] != preds[zero][i]]
    broke = [i for i in range(len(tests)) if preds[zero][i] == gold[i] != preds[student][i]]

    # The base model's most common mistakes, and what the student does on those same tweets.
    conf = collections.Counter((gold[i], preds[zero][i]) for i in range(len(tests)) if preds[zero][i] != gold[i])
    top = []
    for (g, p), k in conf.most_common(5):
        idx = [i for i in range(len(tests)) if gold[i] == g and preds[zero][i] == p]
        top.append([f"true <b>{g}</b>, base said <b>{p}</b>", str(k),
                    f"{sum(preds[student][i] == g for i in idx) / len(idx):.0%}"])

    def card(i: int) -> str:
        return R.chat_card(tests[i]["text"],
                           f"base: {preds[zero][i]}   ·   fine-tuned: {preds[student][i]}",
                           title=f"true label: {gold[i]}", width=420)

    R.live(
        R.intro(
            f"The fine-tuned adapter (<code>{R.esc(model)}</code>, no examples in the prompt) labels "
            f"<b>{s[student]['acc']:.1%}</b> of {len(tests):,} held-out tweets correctly, against "
            f"<b>{s[zero]['acc']:.1%}</b> for the base model with the same prompt and "
            f"<b>{s[few]['acc']:.1%}</b> when the prompt also shows it two labelled examples per class. "
            f"Macro F1 (every class counts the same): {s[zero]['macro_f1']:.2f} → "
            f"<b>{s[student]['macro_f1']:.2f}</b>."),
        R.bars([(k, v["acc"] * 100) for k, v in s.items()], "accuracy on the test split",
               unit="%", fmt="{:.1f}"),
        R.explain(
            how="Same tweets, same instruction, greedy decoding, thinking off for all three.",
            notice="Few-shot examples are the usual first fix for a model that doesn't match your "
                   "labels. Compare its bar with the fine-tune's: showing 12 examples is not the same "
                   "as training on thousands."),
        R.h3("Per class: F1"),
        R.table(["", *labels], [[l, *[f"{s[k]['f1'][l]:.2f}" for k in labels]] for l in LABELS]
                + [["<b>macro</b>", *[f"<b>{s[k]['macro_f1']:.2f}</b>" for k in labels]]]),
        R.h3("Where the base model goes wrong, and whether the fine-tune fixed it"),
        R.table(["base model's mistake", "tweets", "fine-tune right on them"], top),
        R.explain(
            how="The base model's five most common confusions on the test split. The last column is "
                "the fine-tuned model's accuracy on exactly those tweets.",
            notice="These are disagreements about convention, not ignorance: the model knows what love "
                   "and joy are, but not that these annotators call a warm, affectionate tweet love."),
        R.row(_confusion(preds[zero], gold, "base · zero-shot (rows sum to 100%)"),
              _confusion(preds[student], gold, "lora · zero-shot (rows sum to 100%)")),
        R.h3(f"Fixed by the fine-tune: {len(fixed)}   ·   broken by it: {len(broke)}"),
        R.row("".join(card(i) for i in fixed[:4])),
        R.details(f"{len(broke)} tweets the fine-tune got wrong that the base model got right",
                  R.row("".join(card(i) for i in broke[:4]))),
    )
    return "\n".join(f"{k}: acc {v['acc']:.4f}, macro_f1 {v['macro_f1']:.4f}" for k, v in s.items())


if __name__ == "__main__":
    flyte.init_from_config()
    run = flyte.run(evaluate_emotion)
    print(run.url)
