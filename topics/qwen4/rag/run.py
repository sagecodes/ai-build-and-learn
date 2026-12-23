"""Collect the repo's markdown, upload it, and run the RAG pipeline on the devbox.

    python run.py              # 80 questions + the chat app (~25 min, needs the Qwen4 vLLM app)
    python run.py --smoke      # 12 questions, no app

The corpus is every *.md under ../../ (topics/), minus hidden folders (vendored repos live
in .vendor), virtualenvs, and this demo's own folder (its README describes the eval).
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import shutil
import tempfile

import flyte
import flyte.io

HERE = pathlib.Path(__file__).parent
TOPICS = HERE.parent.parent  # build-learn/topics
SKIP = {"node_modules", "site-packages", "__pycache__", "upstream"}  # upstream = vendored clones
SEP = "__"  # stands in for "/" in uploaded file names


def collect(dest: pathlib.Path) -> tuple[int, str]:
    n, h = 0, hashlib.sha256()
    for p in sorted(TOPICS.rglob("*.md")):
        rel = p.relative_to(TOPICS.parent)
        if any(part.startswith(".") or part in SKIP for part in rel.parts) or HERE in p.parents:
            continue
        # Flat names: flyte 2.2.1's upload_dir drops subfolders (every file lands under its
        # bare name, so 90 README.md files overwrite each other). build_index decodes "__".
        shutil.copy(p, dest / str(rel).replace("/", SEP))
        h.update(str(rel).encode() + b"\0" + p.read_bytes())
        n += 1
    return n, h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--questions", type=int, default=80)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    flyte.init_from_config(root_dir=HERE)
    import pipeline

    with tempfile.TemporaryDirectory() as tmp:
        n, digest = collect(pathlib.Path(tmp))
        # Content hash as the cache key: unchanged READMEs reuse the cached index.
        corpus = flyte.io.Dir.from_local_sync(tmp, dir_cache_key=digest)
        print(f"corpus: {n} markdown files, hash {digest}")
        run = flyte.run(pipeline.rag_pipeline, corpus=corpus,
                        n_questions=12 if args.smoke else args.questions, k=args.k, deploy=not args.smoke)
    print(f"run: {run.url}", flush=True)
    run.wait()


if __name__ == "__main__":
    main()
