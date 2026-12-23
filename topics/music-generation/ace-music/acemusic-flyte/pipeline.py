"""ACE Music V1 Flash on Flyte: one brief, several takes, one report you can listen to.

    flyte run pipeline.py song                         # the Bill Harding ballad, 2 takes
    flyte run pipeline.py song --brief smoke --seeds '[42]'
    flyte run pipeline.py song --seeds '[1, 2, 3, 4]'  # more takes of the same song
    flyte run pipeline.py genres                       # nine genres, original lyrics, one report

Each seed is a different song for the same prompt (different plan, different melody),
so `--seeds` is the "try a few takes and keep the best one" button. One GPU task loads
the three workers once and renders every take against them; the report repaints
after each take so the first one is playable while the next is still singing.
"""

from __future__ import annotations

from pathlib import Path

import flyte
import flyte.io

import flash_core
import prompts
from config import MODEL_PATTERNS, MODEL_REPO, gpu_env

OUT = Path("/tmp/acemusic")


@gpu_env.task(report=True)
async def song(
    brief: str = "bill-harding",
    seeds: list[int] = [42, 7],
    duration: float = 0.0,
    drafter: bool = False,
) -> flyte.io.Dir:
    """Render `brief` once per seed. duration 0 lets the model's plan pick the length."""
    b = prompts.get_brief(brief)
    dur = duration or b.duration
    meta = f"{len(seeds)} take{'s' if len(seeds) > 1 else ''}" + (" · DSpark drafter on" if drafter else "")

    def page(cards: list[str], pending: int) -> str:
        return flash_core.render_report(
            title=b.title, brief_key=b.key, caption=b.caption, lyrics=b.lyrics,
            duration=dur, takes=cards, pending=pending, meta=meta,
        )

    await flyte.report.replace.aio(page([], len(seeds)))
    await flyte.report.flush.aio()

    models = flash_core.resolve_models(MODEL_REPO, MODEL_PATTERNS)
    engine = flash_core.FlashEngine(models, OUT, drafter=drafter)
    cards: list[str] = []
    takes: list[flash_core.Take] = []
    try:
        for i, seed in enumerate(seeds):
            take = engine.render(b.caption, b.lyrics, seed, dur, b.overrides())
            print(f"[flash] take {i + 1}/{len(seeds)} seed {seed}: "
                  f"{take.error or f'{take.audio_seconds:.1f}s audio, {take.timings}'}", flush=True)
            print(f"[flash] plan: {take.plan}", flush=True)
            takes.append(take)
            cards.append(flash_core.render_take(take, i, b.key, dur))
            await flyte.report.replace.aio(page(cards, len(seeds) - i - 1))
            await flyte.report.flush.aio()
    finally:
        engine.close()

    # Only the wavs leave the pod: the raw float32 recording and decoder dumps are ~3x bigger.
    keep = OUT / "wavs"
    keep.mkdir(parents=True, exist_ok=True)
    for t in takes:
        if t.wav:
            (keep / f"{b.key}-seed{t.seed}.wav").write_bytes(Path(t.wav).read_bytes())
    return await flyte.io.Dir.from_local(str(keep))


@gpu_env.task(report=True)
async def genres(
    briefs: list[str] = prompts.GENRE_SUITE,
    seed: int = 42,
    drafter: bool = False,
) -> flyte.io.Dir:
    """A tour: one take of each brief, same seed, one report, workers loaded once."""
    bs = [prompts.get_brief(k) for k in briefs]   # fail on a typo before loading anything
    title = "ACE Music V1 Flash: a genre tour"
    meta = f"{len(bs)} songs · seed {seed}" + (" · DSpark drafter on" if drafter else "")
    sections: list[str] = []

    async def paint(done: int):
        await flyte.report.replace.aio(flash_core.render_suite(
            title=title, sections=sections, pending=[b.title for b in bs[done:]], meta=meta))
        await flyte.report.flush.aio()

    await paint(0)
    models = flash_core.resolve_models(MODEL_REPO, MODEL_PATTERNS)
    engine = flash_core.FlashEngine(models, OUT, drafter=drafter)
    keep = OUT / "wavs"
    keep.mkdir(parents=True, exist_ok=True)
    try:
        for i, b in enumerate(bs):
            take = engine.render(b.caption, b.lyrics, seed, b.duration, b.overrides())
            print(f"[flash] {i + 1}/{len(bs)} {b.key}: "
                  f"{take.error or f'{take.audio_seconds:.1f}s audio, {take.timings}'}", flush=True)
            print(f"[flash] plan: {take.plan}", flush=True)
            if take.wav:
                (keep / f"{b.key}-seed{seed}.wav").write_bytes(Path(take.wav).read_bytes())
            sections.append(flash_core.render_song_section(
                title=b.title, caption=b.caption, lyrics=b.lyrics,
                take_html=flash_core.render_take(take, i, b.key, b.duration, heading=f"seed {seed}")))
            await paint(i + 1)
    finally:
        engine.close()
    return await flyte.io.Dir.from_local(str(keep))
