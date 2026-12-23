# Ask the repo: RAG with Qwen4 on Flyte

Retrieval-augmented generation over this repository's own write-ups: every topic README,
plan and note under `topics/`. It's a good corpus for showing what retrieval does,
because the facts in it (a flag value, a step time, a failure cause) exist nowhere else, so the
model cannot have learned them. Without sources it has to say "I don't know"; with the right
chunk it can answer exactly. The gap between those two is what RAG buys.

```
run.py  ── markdown files ──▶ build_index ──▶ make_questions ──▶ evaluate_rag ──▶ deploy_chat
(host)                         chunks +         Qwen4 writes       same questions,    Gradio app:
                               BGE vectors      a question per     three contexts,    retrieval +
                               (flyte.io.Dir)   sampled chunk      recall@k           Qwen4 + sources
```

Everything is CPU except the model, which is the Qwen4 vLLM app from [`../serve`](../serve)
(or the one the fine-tuning and RL demos redeploy with an adapter: the base model keeps its name).

## Run it

```bash
cd topics/qwen4/rag
python run.py            # 80 questions + the chat app, ~10 min with the index cached
python run.py --smoke    # 12 questions, no app
```

The vLLM app must be up (`python ../serve/vllm_server.py`). `run.py` collects the corpus
on the host and uploads it. The index is cached on the corpus's content hash, so a re-run with
unchanged READMEs only re-scores.

Chat UI: `http://qwen4-rag-chat-qwen4-development.localhost:30081/`. Every answer shows the
chunks it was given on the right, so you can tell a retrieval miss from a model mistake. Set
the retriever to `off` to ask the same model with no sources.

## How it works

| step | what | why |
| --- | --- | --- |
| chunk | one chunk per heading section, long sections split on paragraphs (max 1,500 chars) | READMEs are already organized by topic; a heading section is a natural unit of meaning |
| breadcrumb | each chunk starts with `path > H1 > H2` | "8/8 pads" means nothing on its own; the breadcrumb keeps the project and section attached for both retrievers |
| dense | BGE-small embeddings via fastembed (ONNX, CPU, no torch) | understands paraphrase |
| BM25 | `rank-bm25`, tokens keep identifiers whole (`max-num-seqs`, `0.75`) | READMEs are full of exact names that embeddings blur together |
| hybrid | reciprocal rank fusion: each list votes `1 / (60 + rank)` | combines the two without tuning score scales |
| no vector DB | the index is one 1,558 × 384 matrix; search is one matrix-vector product | at this size a database adds moving parts and nothing else |

`retrieval.py` holds the chunking, search and prompts, shared by the pipeline and the chat app.
The chat app image bakes in that file, the server and the embedding model, so the app starts
in seconds without a code bundle or a download.

## Results

Run `rc6zlbbg`, 2026-12-08: 100 files, 1,558 chunks, 80 questions, k=5, Qwen4-35B-A3B with
thinking off.

| context | correct | wrong (committed) | said it didn't know |
| --- | --- | --- | --- |
| no sources | 2% | 0% | 98% |
| top 5 from hybrid search | **95%** | 2% | 2% |
| the exact source chunk (ceiling) | 99% | 0% | 1% |

| retriever | recall@1 | recall@5 | recall@10 | MRR |
| --- | --- | --- | --- | --- |
| dense | 42% | 79% | 91% | 0.60 |
| BM25 | 71% | 89% | 99% | 0.80 |
| hybrid | 60% | **92%** | 96% | 0.75 |

- **The model doesn't bluff.** With no sources it said "I don't know" 98% of the time and
  never committed to a wrong answer. That honesty is what makes a RAG system trustworthy.
  Retrieval adds knowledge; it doesn't have to undo invented answers.
- **Retrieval closes almost all of the gap:** 95% with retrieved chunks against 99% with the exact
  chunk. Of the 4 misses, 3 were retrieval misses: the source ranked 9th, 13th or 15th.
- **Hybrid wins at k=5, but BM25 is strong.** Part of that is how the questions were made:
  each was written while looking at its chunk, so it reuses the chunk's own words, which
  flatters keyword search. Real users paraphrase more, which is where dense search earns its place.
- **Some misses are the question's fault.** "How long can LTX-Video generate a clip in under
  a minute?" came from the line "~5s clip in under a minute", so the reference was the clip
  length (5 s). The model read it as generation time and answered with the measured 33 s
  from another README, which is correct and was graded wrong. Generated eval sets need a look
  before their numbers are trusted.
- **It surfaces real inconsistencies.** Asked what `gpu-memory-utilization` to use on the
  Spark, the chat app cites both the Gemma 4 guide's 0.85 and the GB10 rule's 0.75, and
  explains when each applies.

### Caveats

- Qwen4 writes the questions and grades the answers. Grading is a matching task against a
  reference answer, but treat the percentages as close, not exact.
- One question per chunk, at most two chunks per file, chunks that contain a number: the
  eval is about facts, not summaries or reasoning across documents.

## Files

| file | what |
| --- | --- |
| `run.py` | collects the corpus on the host, uploads it, runs the pipeline |
| `pipeline.py` | `build_index`, `make_questions`, `evaluate_rag`, `rag_pipeline` and the report |
| `retrieval.py` | chunking, the three retrievers, the prompts |
| `chat_app.py` / `chat_server.py` | the Gradio app as a Flyte app, deployed by the pipeline |
| `config.py` | image (fastembed, rank-bm25, gradio; model baked in), task env, vLLM address |
| `report.py` | HTML helpers for the Flyte reports (shared with the other qwen4 demos) |
