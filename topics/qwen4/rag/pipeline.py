"""Qwen4 RAG over this repo's own write-ups, as a Flyte pipeline.

    build_index      READMEs -> heading-sized chunks -> BGE vectors + BM25   (a flyte.io.Dir)
    make_questions   Qwen4 writes one factual question per sampled chunk, with its answer
    evaluate_rag     the same questions three ways: no sources, retrieved sources, and the
                     exact source chunk (the ceiling); plus recall@k for every retriever
    deploy_chat      the Gradio app on this index

The corpus is uploaded from the host by run.py; nothing here reads the repo directly.

    python run.py              # everything, ~25 min
    python run.py --smoke      # 12 questions
"""

from __future__ import annotations

import asyncio
import collections
import json
import logging
import pathlib
import random
import re
import tempfile
import time

import flyte
import flyte.io

import report as R
from chat_app import deploy_chat  # noqa: F401  (registers the task in the bundle)
from config import MODEL, VLLM_URL, rag_env
from retrieval import EMBED_MODEL, Index, chunk_markdown, closed_messages, embedder, rag_messages

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
log = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

METHODS = ("dense", "bm25", "hybrid")


# ── vLLM helpers ──────────────────────────────────────────────────────────────

async def wait_ready(timeout_s: int = 1200) -> None:
    """The vLLM app may be scaled to zero: the first request wakes it."""
    import httpx

    t0 = time.time()
    async with httpx.AsyncClient(timeout=30) as c:
        while time.time() - t0 < timeout_s:
            try:
                r = await c.get(f"{VLLM_URL}/v1/models")
                if r.status_code == 200 and MODEL in r.text:
                    log.info(f"vLLM ready ({time.time() - t0:.0f}s): {[m['id'] for m in r.json()['data']]}")
                    return
            except Exception:  # noqa: BLE001
                pass
            await asyncio.sleep(15)
    raise TimeoutError(f"{VLLM_URL} not serving {MODEL} after {timeout_s}s: deploy ../serve first")


async def chat_all(message_lists: list[list[dict]], max_tokens: int, concurrency: int = 16,
                   label: str = "") -> list[str]:
    """Every conversation through Qwen4, thinking off, greedy; order preserved."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=f"{VLLM_URL}/v1", api_key="x", timeout=600)
    sem = asyncio.Semaphore(concurrency)
    done = 0

    async def one(msgs):
        nonlocal done
        async with sem:
            for attempt in range(3):
                try:
                    r = await client.chat.completions.create(
                        model=MODEL, messages=msgs, max_tokens=max_tokens, temperature=0.0,
                        extra_body={"chat_template_kwargs": {"reasoning_effort": "off"}})
                    out = r.choices[0].message.content or ""
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 2:
                        raise
                    log.warning(f"retrying after {e!r}")
                    await asyncio.sleep(5)
        done += 1
        if done % 20 == 0 or done == len(message_lists):
            log.info(f"{label} {done}/{len(message_lists)}")
        return out

    return await asyncio.gather(*[one(m) for m in message_lists])


# ── 1. index ──────────────────────────────────────────────────────────────────

@rag_env.task(cache="auto", report=True)
async def build_index(corpus: flyte.io.Dir) -> flyte.io.Dir:
    """Chunk every markdown file on its headings and embed the chunks."""
    root = pathlib.Path(await corpus.download())
    files = sorted(p for p in root.rglob("*.md"))
    # run.py uploads flat names ("topics__v-jepa__README.md"): decode them back to paths.
    chunks = [c for p in files for c in chunk_markdown(p.name.replace("__", "/"), p.read_text(errors="ignore"))]
    log.info(f"{len(files)} files -> {len(chunks)} chunks; embedding with {EMBED_MODEL}")
    t = time.time()
    index = Index.build(chunks, embedder())
    log.info(f"embedded in {time.time() - t:.0f}s")
    out = pathlib.Path(tempfile.mkdtemp(prefix="rag_index_"))
    index.save(out)

    per_topic = collections.Counter(c["path"].split("/")[1] if c["path"].startswith("topics/") else c["path"]
                                    for c in chunks)
    sizes = [len(c["text"]) for c in chunks]
    await flyte.report.replace.aio(R.STYLE + "<h2>The index</h2>" + R.intro(
        f"<b>{len(files)}</b> markdown files became <b>{len(chunks):,}</b> chunks, one per heading "
        f"section (long sections split on paragraphs, max 1,500 characters; mean {sum(sizes) // len(sizes)}). "
        f"Each chunk starts with its breadcrumb, e.g. <code>{R.esc(chunks[len(chunks) // 2]['crumb'][:110])}</code>, "
        f"so a bare number keeps the project and section it belongs to. Embedded with <b>{EMBED_MODEL}</b> "
        f"on CPU in {time.time() - t:.0f} s.")
        + R.bars(per_topic.most_common(15), "chunks per topic (top 15)", fmt="{:.0f}"))
    await flyte.report.flush.aio()
    return await flyte.io.Dir.from_local(str(out))


# ── 2. questions ──────────────────────────────────────────────────────────────

QUESTION_PROMPT = """Below is one section of a README from a repository of machine-learning demos.

{chunk}

Write ONE question that someone using this repository might ask, whose answer is a specific fact stated in this section: a number, a setting, a name, or a cause. Rules:
- The question must make sense on its own. Name the project or tool it is about. Never say "this section", "the README" or "the document".
- The answer must be short (a few words or a number) and stated in the section.
Reply with JSON only: {{"question": "...", "answer": "..."}}. If the section has no such fact, reply {{"question": null}}."""


def _json(s: str) -> dict:
    m = re.search(r"\{.*\}", s, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


@rag_env.task(cache="auto", report=True)
async def make_questions(index: flyte.io.Dir, n: int = 80, seed: int = 0) -> flyte.io.File:
    """Sample fact-bearing chunks (at most 2 per file) and have Qwen4 write a question for each."""
    chunks = [json.loads(line) for line in (pathlib.Path(await index.download()) / "chunks.jsonl").open()]
    pool = [c for c in chunks if len(c["text"]) >= 500 and re.search(r"\d", c["text"].split("\n\n", 1)[-1])]
    random.Random(seed).shuffle(pool)
    per_file, picked = collections.Counter(), []
    for c in pool:
        if per_file[c["path"]] < 2:
            per_file[c["path"]] += 1
            picked.append(c)
    picked = picked[: int(n * 1.3)]  # some get rejected below
    log.info(f"{len(pool)} candidate chunks; asking for {len(picked)} questions")

    await wait_ready()
    outs = await chat_all([[{"role": "user", "content": QUESTION_PROMPT.format(chunk=c["text"])}] for c in picked],
                          max_tokens=300, label="questions")
    qs, rejected = [], collections.Counter()
    for c, out in zip(picked, outs):
        j = _json(out)
        q, a = (j.get("question") or "").strip(), str(j.get("answer") or "").strip()
        if not q or not a:
            rejected["no fact / bad JSON"] += 1
        elif re.search(r"\b(this|the) (section|readme|document|text|passage)\b", q, re.I):
            rejected["not self-contained"] += 1
        elif len(a) > 120:
            rejected["answer too long"] += 1
        else:
            qs.append({"question": q, "answer": a, "chunk_id": c["id"], "path": c["path"]})
    qs = qs[:n]
    log.info(f"kept {len(qs)} questions; rejected {dict(rejected)}")

    out = pathlib.Path(tempfile.mkdtemp()) / "questions.jsonl"
    out.write_text("".join(json.dumps(q) + "\n" for q in qs))
    await flyte.report.replace.aio(R.STYLE + "<h2>The questions</h2>" + R.intro(
        f"Qwen4 wrote <b>{len(qs)}</b> questions, one per sampled chunk (chunks that contain a number, at "
        f"most two per file, so no single long README dominates). Rejected: "
        f"{', '.join(f'{v} {k}' for k, v in rejected.items()) or 'none'}. Every question remembers the chunk "
        "it came from: that is what makes retrieval measurable.")
        + R.table(["question", "answer", "from"],
                  [[R.esc(q["question"]), R.esc(q["answer"]), f"<code>{R.esc(q['path'])}</code>"] for q in qs[:25]],
                  caption="first 25"))
    await flyte.report.flush.aio()
    return await flyte.io.File.from_local(str(out))


# ── 3. evaluate ───────────────────────────────────────────────────────────────

JUDGE_PROMPT = """Question: {question}
Reference answer: {answer}
Candidate answer: {candidate}

Grade the candidate against the reference. Reply with one word:
CORRECT - it states the reference fact (wording may differ; extra correct detail is fine)
ABSTAIN - it says it doesn't know or can't find it, without committing to an answer
WRONG - it commits to an answer that contradicts or misses the reference fact"""

CONDITIONS = {"closed": "no sources", "rag": "retrieved sources", "oracle": "the exact source chunk"}
COLORS = {"closed": R.MUTED, "rag": R.BLUE, "oracle": R.AQUA}


def _grade(s: str) -> str:
    s = s.strip().upper()
    return next((g for g in ("CORRECT", "ABSTAIN", "WRONG") if s.startswith(g)), "WRONG")


@rag_env.task(report=True)
async def evaluate_rag(index: flyte.io.Dir, questions: flyte.io.File, k: int = 5) -> flyte.io.File:
    idx = Index.load(pathlib.Path(await index.download()))
    qs = [json.loads(line) for line in open(await questions.download())]
    log.info(f"{len(qs)} questions, k={k}")

    # Retrieval alone: where does each question's source chunk rank under each retriever?
    t = time.time()
    for q in qs:
        q["rank"] = {m: idx.rank_of(q["question"], q["chunk_id"], m) for m in METHODS}
    log.info(f"ranked in {time.time() - t:.0f}s")

    # Generation: the same model, three kinds of context.
    hits = [idx.search(q["question"], k, "hybrid") for q in qs]
    oracle_hit = [[type(h[0])(idx.chunks[idx.by_id[q["chunk_id"]]], 1.0, 1)] for q, h in zip(qs, hits)]
    await wait_ready()
    prompts = {"closed": [closed_messages(q["question"]) for q in qs],
               "rag": [rag_messages(q["question"], h) for q, h in zip(qs, hits)],
               "oracle": [rag_messages(q["question"], h) for q, h in zip(qs, oracle_hit)]}
    answers = {c: await chat_all(p, max_tokens=400, label=f"answer/{c}") for c, p in prompts.items()}
    grades = {}
    for c in CONDITIONS:
        judged = await chat_all(
            [[{"role": "user", "content": JUDGE_PROMPT.format(question=q["question"], answer=q["answer"],
                                                              candidate=a)}] for q, a in zip(qs, answers[c])],
            max_tokens=5, label=f"judge/{c}")
        grades[c] = [_grade(g) for g in judged]
    for i, q in enumerate(qs):
        q["answers"] = {c: answers[c][i] for c in CONDITIONS}
        q["grades"] = {c: grades[c][i] for c in CONDITIONS}
        q["retrieved"] = [h.chunk["id"] for h in hits[i]]

    out = pathlib.Path(tempfile.mkdtemp()) / "results.jsonl"
    out.write_text("".join(json.dumps(q) + "\n" for q in qs))
    await flyte.report.replace.aio(_report(qs, k, len(idx.chunks)))
    await flyte.report.flush.aio()
    return await flyte.io.File.from_local(str(out))


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def _report(qs: list[dict], k: int, n_chunks: int) -> str:
    n = len(qs)
    share = {c: {g: sum(q["grades"][c] == g for q in qs) / n for g in ("CORRECT", "WRONG", "ABSTAIN")}
             for c in CONDITIONS}
    recall = {m: {kk: sum(q["rank"][m] <= kk for q in qs) / n for kk in (1, k, 10)} for m in METHODS}
    mrr = {m: sum(1 / q["rank"][m] for q in qs) / n for m in METHODS}
    rag_miss = [q for q in qs if q["grades"]["rag"] != "CORRECT"]
    retr_miss = [q for q in rag_miss if q["chunk_id"] not in q["retrieved"]]
    best = max(METHODS, key=lambda m: recall[m][k])

    head = R.intro(
        f"<b>{n}</b> questions about this repository's own write-ups, each written by Qwen4 from one chunk "
        f"of the {n_chunks:,}-chunk index. With no sources, Qwen4 gets <b>{_pct(share['closed']['CORRECT'])}</b> "
        f"right (and commits to a wrong answer {_pct(share['closed']['WRONG'])} of the time). With the "
        f"top {k} chunks from hybrid search it gets <b>{_pct(share['rag']['CORRECT'])}</b>; handed the exact "
        f"source chunk, <b>{_pct(share['oracle']['CORRECT'])}</b>.")
    outcome = R.table(
        ["context", "correct", "wrong (committed)", "said it didn't know"],
        [[CONDITIONS[c], _pct(share[c]["CORRECT"]), _pct(share[c]["WRONG"]), _pct(share[c]["ABSTAIN"])]
         for c in CONDITIONS])
    acc = R.bars([(CONDITIONS[c], 100 * share[c]["CORRECT"]) for c in CONDITIONS], "answered correctly",
                 unit="%", fmt="{:.0f}", colors=[COLORS[c] for c in CONDITIONS])
    explain1 = R.explain(
        how="Same model (Qwen4-35B-A3B, thinking off, greedy), same questions; only the context changes. "
            "Qwen4 also grades each answer against the reference, so treat the numbers as close, not exact.",
        notice="The gap between no sources and the exact chunk is what the model can't know on its own. The gap "
               "between retrieved sources and the exact chunk is what retrieval still loses.")

    rtab = R.table(["retriever", "recall@1", f"recall@{k}", "recall@10", "MRR"],
                   [[m, _pct(recall[m][1]), _pct(recall[m][k]), _pct(recall[m][10]), f"{mrr[m]:.2f}"]
                    for m in METHODS])
    explain2 = R.explain(
        how=f"recall@{k}: how often the chunk a question was written from is among the top {k} results. No LLM "
            "involved: this is the retriever alone.",
        notice=f"{best} finds the source most often at k={k}. Dense search understands paraphrase; BM25 matches "
               "exact tokens like flag names and run ids, which READMEs are full of. Hybrid fuses the two rankings. "
               "One bias to keep in mind: each question was written while looking at its chunk, so it tends to reuse "
               "the chunk's own words, which flatters BM25. Questions from real users paraphrase more.")

    attribution = R.intro(
        f"Of the {len(rag_miss)} question{'s' * (len(rag_miss) != 1)} RAG did not get right, <b>{len(retr_miss)}</b> had a retrieval miss "
        f"(the source chunk was not in the top {k}) and <b>{len(rag_miss) - len(retr_miss)}</b> had the source in "
        "hand and still missed: either the model misread it, or the question has other valid answers elsewhere "
        "in the repo.")

    def card(q, cond):
        return R.chat_card(q["question"], q["answers"][cond][:700],
                           meta=f"{CONDITIONS[cond]}: {q['grades'][cond].lower()} · reference: {q['answer']}")

    fixed = [q for q in qs if q["grades"]["closed"] == "WRONG" and q["grades"]["rag"] == "CORRECT"][:4]
    gen_miss = [q for q in rag_miss if q not in retr_miss][:3]
    examples = (R.h3("Confidently wrong without sources, right with them") + "".join(
        R.row(card(q, "closed"), card(q, "rag")) for q in fixed)) if fixed else ""
    if retr_miss:
        examples += R.h3("Retrieval missed the source") + "".join(
        card(q, "rag") + f"<div style='font-size:12px;color:{R.INK2}'>source <code>{R.esc(q['chunk_id'])}</code>"
        f" ranked {q['rank']['hybrid']} by hybrid</div>" for q in retr_miss[:3])
    if gen_miss:
        examples += R.h3("Source retrieved, answer still graded wrong") + "".join(card(q, "rag") for q in gen_miss)

    return (R.STYLE + "<h2>Did retrieval help?</h2>" + head + R.row(acc, outcome) + explain1
            + R.h3("The retrievers alone") + rtab + explain2
            + R.h3("Where the RAG misses come from") + attribution + examples)


# ── pipeline ──────────────────────────────────────────────────────────────────

@rag_env.task(report=True)
async def rag_pipeline(corpus: flyte.io.Dir, n_questions: int = 80, k: int = 5, deploy: bool = True) -> flyte.io.Dir:
    index = await build_index(corpus)
    questions = await make_questions(index, n=n_questions)
    await evaluate_rag(index, questions, k=k)
    if deploy:
        url = await deploy_chat(index)
        log.info(f"chat UI: {url}")
    return index
