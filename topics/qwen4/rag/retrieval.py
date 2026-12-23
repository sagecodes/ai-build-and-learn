"""Chunking and search, shared by the pipeline and the chat app.

No vector database: the corpus is ~1,500 chunks, so the whole index is one float32
matrix (chunks x 384) and a search is one matrix-vector product. Three retrievers:

  dense   - BGE-small embeddings (fastembed, ONNX on CPU), cosine similarity
  bm25    - classic keyword scoring (rank-bm25); wins on exact names, flags, numbers
  hybrid  - reciprocal rank fusion of the two (each list votes 1 / (60 + rank))

The repo's READMEs are full of identifiers (`--max-num-seqs`, `rustfs`, run ids) that
an embedding model blurs together, which is why the hybrid exists. evaluate_rag
measures all three on the same questions.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_CACHE = "/opt/fastembed"  # baked into the image, so pods don't download it
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # BGE's query instruction
RRF_K = 60
MAX_CHARS = 1500
MIN_CHARS = 60

_HEADING = re.compile(r"^(#{1,4})\s+(.*\S)\s*$")


# ── chunking ──────────────────────────────────────────────────────────────────

def _split(text: str, limit: int) -> list[str]:
    """Split an over-long section on paragraph, then line, boundaries."""
    if len(text) <= limit:
        return [text]
    for sep in ("\n\n", "\n"):
        parts, out, buf = text.split(sep), [], ""
        if len(parts) == 1:
            continue
        for p in parts:
            if buf and len(buf) + len(sep) + len(p) > limit:
                out.append(buf)
                buf = p
            else:
                buf = f"{buf}{sep}{p}" if buf else p
        if buf:
            out.append(buf)
        return [piece for o in out for piece in _split(o, limit)]
    return [text[i:i + limit] for i in range(0, len(text), limit)]


def chunk_markdown(path: str, text: str) -> list[dict]:
    """One chunk per heading section (split further if long), headed by its breadcrumb.

    The breadcrumb ("topics/v-jepa/README.md > Results > walk") is part of the chunk
    text, so both retrievers see which project and section a number belongs to: a bare
    "8/8 pads" means nothing without it.
    """
    chunks: list[dict] = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []
    fence = False

    def flush():
        content = "\n".join(body).strip()
        body.clear()
        if len(content) < MIN_CHARS:
            return
        crumb = " > ".join([path] + [t for _, t in stack])
        for j, piece in enumerate(_split(content, MAX_CHARS)):
            chunks.append({"id": f"{path}#{len(chunks)}", "path": path, "crumb": crumb,
                           "text": f"{crumb}\n\n{piece}"})

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
        m = None if fence else _HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            stack = [(lv, t) for lv, t in stack if lv < level] + [(level, m.group(2).strip("# "))]
        else:
            body.append(line)
    flush()
    return chunks


# ── search ────────────────────────────────────────────────────────────────────

_WORD = re.compile(r"[a-z0-9][a-z0-9_.\-]*[a-z0-9]|[a-z0-9]")


def bm25_tokens(text: str) -> list[str]:
    """Lowercase words, keeping identifiers like max-num-seqs and 0.75 whole."""
    return _WORD.findall(text.lower())


def embedder(cache_dir: str | None = EMBED_CACHE):
    from fastembed import TextEmbedding

    if cache_dir and not Path(cache_dir).exists():
        cache_dir = None
    return TextEmbedding(EMBED_MODEL, cache_dir=cache_dir, threads=4)


def embed(model, texts: list[str], query: bool = False):
    import numpy as np

    if query:
        texts = [QUERY_PREFIX + t for t in texts]
    # batch 16 peaks at 0.9 GB RSS; batch 64 at 3.1 GB (ONNX activations, 512-token chunks)
    v = np.array(list(model.embed(texts, batch_size=16)), dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@dataclass
class Hit:
    chunk: dict
    score: float
    rank: int


class Index:
    """chunks.jsonl + vectors.npy on disk; BM25 is rebuilt on load (it takes a second)."""

    def __init__(self, chunks: list[dict], vectors, model=None):
        from rank_bm25 import BM25Okapi

        self.chunks, self.vectors, self.model = chunks, vectors, model
        self.bm25 = BM25Okapi([bm25_tokens(c["text"]) for c in chunks])
        self.by_id = {c["id"]: i for i, c in enumerate(chunks)}

    @classmethod
    def build(cls, chunks: list[dict], model) -> "Index":
        return cls(chunks, embed(model, [c["text"] for c in chunks]), model)

    def save(self, out: Path) -> None:
        import numpy as np

        out.mkdir(parents=True, exist_ok=True)
        (out / "chunks.jsonl").write_text("".join(json.dumps(c) + "\n" for c in self.chunks))
        np.save(out / "vectors.npy", self.vectors)
        (out / "meta.json").write_text(json.dumps({"embed_model": EMBED_MODEL, "chunks": len(self.chunks)}))

    @classmethod
    def load(cls, path: Path, model=None) -> "Index":
        import numpy as np

        chunks = [json.loads(line) for line in (path / "chunks.jsonl").open()]
        return cls(chunks, np.load(path / "vectors.npy"), model or embedder())

    def ranking(self, query: str, method: str = "hybrid") -> list[tuple[int, float]]:
        """Every chunk index, best first, with its score."""
        import numpy as np

        if method == "dense":
            s = self.vectors @ embed(self.model, [query], query=True)[0]
        elif method == "bm25":
            s = np.asarray(self.bm25.get_scores(bm25_tokens(query)))
        elif method == "hybrid":
            s = np.zeros(len(self.chunks))
            for m in ("dense", "bm25"):
                for r, (i, _) in enumerate(self.ranking(query, m)):
                    s[i] += 1.0 / (RRF_K + r + 1)
        else:
            raise ValueError(method)
        order = np.argsort(-s)
        return [(int(i), float(s[i])) for i in order]

    def search(self, query: str, k: int = 5, method: str = "hybrid") -> list[Hit]:
        return [Hit(self.chunks[i], score, r + 1)
                for r, (i, score) in enumerate(self.ranking(query, method)[:k])]

    def rank_of(self, query: str, chunk_id: str, method: str) -> int:
        """1-based rank of one chunk for a query (for recall@k)."""
        target = self.by_id[chunk_id]
        return next(r + 1 for r, (i, _) in enumerate(self.ranking(query, method)) if i == target)


# ── prompting ─────────────────────────────────────────────────────────────────

RAG_SYSTEM = (
    "You answer questions about a personal repository of machine-learning demos run on a "
    "DGX Spark with Flyte. Use only the numbered sources. Cite the sources you used like [2]. "
    "If the sources do not contain the answer, say you don't know: do not guess.")
CLOSED_SYSTEM = (
    "You answer questions about a personal repository of machine-learning demos run on a "
    "DGX Spark with Flyte. Answer briefly. If you don't know, say you don't know: do not guess.")


def rag_messages(question: str, hits: list[Hit]) -> list[dict]:
    sources = "\n\n".join(f"[{n}] {h.chunk['text']}" for n, h in enumerate(hits, 1))
    return [{"role": "system", "content": RAG_SYSTEM},
            {"role": "user", "content": f"Sources:\n\n{sources}\n\nQuestion: {question}"}]


def closed_messages(question: str) -> list[dict]:
    return [{"role": "system", "content": CLOSED_SYSTEM}, {"role": "user", "content": question}]
