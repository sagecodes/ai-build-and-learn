"""LTX-2.5 on Flyte: download the weights safely, then make video with sound.

    flyte run pipeline.py download_weights --dry_run   # plan + disk check, ~10MB
    flyte run pipeline.py download_weights             # ~72GB into the shared cache, once
    flyte run pipeline.py showcase                     # both suites, one model load
    flyte run pipeline.py showcase --suite duration
    flyte run pipeline.py one --prompt "..."           # a single clip
    flyte run pipeline.py main                         # download_weights -> showcase

download_weights writes ONCE into the devbox hostPath cache (see config.py) and
returns an `LTXWeights` reference (repo, HF revision, path, size). The GPU tasks
take that reference as an input, so a run's inputs say exactly which weights it
used. It is not a Flyte Dir on purpose: a Dir would copy 72GB into rustfs.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from pathlib import Path

import flyte
import flyte.io
import flyte.report

import ltx_core as core
import prompts as P
from config import REPO, WEIGHTS_DIR, WEIGHTS_HOST_DIR, download_env, gpu_env, orch_env
from ltx_core import LTXWeights

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
log = logging.getLogger(__name__)


def _log(msg: str) -> None:
    log.info(msg)


async def _show(html: str) -> None:
    # replace, not log: log() appends a full copy of the page on every repaint.
    await flyte.report.replace.aio(html)
    await flyte.report.flush.aio()


# ─────────────────────────────────────────────────────────────────────────────
# download_weights
# ─────────────────────────────────────────────────────────────────────────────

def _plan_html(plan: core.StagePlan, disk: dict, state: str) -> str:
    rows = "".join(
        f"<tr><td>{core.esc(c)}</td><td>{sum(plan.sizes[f] for f in plan.files if f.startswith(c + '/')) / 1e9:.1f} GB</td></tr>"
        for c in plan.components)
    skip = "".join(
        f"<tr><td>{core.esc(f)}</td><td>{n / 1e9:.1f} GB</td></tr>"
        for f, n in sorted(plan.skipped.items(), key=lambda x: -x[1]))
    d = disk
    bar_total = d["total_gb"]
    used = bar_total - d["free_gb"]
    pct = lambda x: f"{100 * x / bar_total:.1f}%"
    diskbar = (
        '<div style="position:relative;height:22px;background:#e6efe6;border-radius:4px;width:100%">'
        f'<div style="position:absolute;left:0;top:0;bottom:0;width:{pct(used)};background:#9aa;border-radius:4px 0 0 4px"></div>'
        f'<div style="position:absolute;left:{pct(used)};top:0;bottom:0;width:{pct(min(plan.total_gb, d["free_gb"]))};background:#4a7bd0"></div>'
        f'<div style="position:absolute;left:{pct(bar_total - d["evict_line_gb"])};top:-3px;bottom:-3px;width:2px;background:#c33"></div>'
        '</div><div class="m">grey: used now · blue: this download · red line: kubelet eviction (15% free)</div>')
    return core.page(
        "Downloading LTX-2.5 weights", state,
        f"<h2>Disk</h2>{diskbar}"
        f"<table><tr><td>node free now</td><td>{d['free_gb']:.0f} GB of {d['total_gb']:.0f} GB</td></tr>"
        f"<tr><td>eviction line</td><td>{d['evict_line_gb']:.0f} GB free</td></tr>"
        f"<tr><td>this download</td><td>{plan.total_gb:.1f} GB</td></tr>"
        f"<tr><td>room left after</td><td>{d['free_gb'] - plan.total_gb - d['evict_line_gb']:.0f} GB above the line</td></tr></table>"
        f"<h2>Fetched ({plan.total_gb:.1f} GB, {len(plan.files)} files)</h2><table>{rows}</table>"
        f"<h2>Skipped ({plan.skipped_gb:.1f} GB): in the repo, not loaded by LTX2Pipeline</h2>"
        f"<table>{skip}</table>"
        + (f"<div class='m'>{core.esc('; '.join(plan.notes))}</div>" if plan.notes else ""))


@download_env.task(report=True, retries=1)
async def download_weights(with_enhancer: bool = False, dry_run: bool = False) -> LTXWeights:
    """Download exactly the files LTX2Pipeline loads into the shared hostPath cache.

    Idempotent: files already present at the right size are not fetched again.
    Refuses to start if the download would push the node near the eviction line,
    and aborts mid-way if something else eats the disk.
    """
    import asyncio

    token = os.environ.get("HF_TOKEN")
    dest = Path(WEIGHTS_DIR)
    dest.mkdir(parents=True, exist_ok=True)

    # 1. metadata only (~10MB): every config + index + tokenizer.
    await _show(core.page("Downloading LTX-2.5 weights", "reading the repo's index files", ""))
    await asyncio.to_thread(core.download_guarded, REPO, dest, token,
                            core.METADATA_PATTERNS, _log, 5)
    plan = core.build_plan(REPO, dest, token, with_enhancer=with_enhancer)
    todo = core.missing_files(plan, dest)
    need_gb = sum(plan.sizes[f] for f in todo) / 1e9
    _log(f"[download] plan: {plan.total_gb:.1f}GB in {len(plan.files)} files, "
         f"{need_gb:.1f}GB still missing; skipping {plan.skipped_gb:.1f}GB")
    _log("[download] transformer config: " + json.dumps(core.describe_transformer(str(dest)))[:1500])
    tf_full = dest / "transformer_full" / "config.json"
    if tf_full.exists():
        _log("[download] transformer_full config: " + tf_full.read_text()[:1500])

    disk = core.disk_status(str(dest))
    if dry_run:
        await _show(_plan_html(plan, disk, f"dry run: {need_gb:.1f} GB would be downloaded"))
        return LTXWeights(repo=REPO, revision=plan.revision, path=WEIGHTS_DIR,
                          host_path=WEIGHTS_HOST_DIR, size_gb=round(plan.total_gb, 2),
                          num_files=len(plan.files), has_enhancer=with_enhancer,
                          downloaded_at="", ready=False)

    if todo:
        # 2. disk preflight, then the guarded download.
        try:
            disk = core.check_disk_preflight(str(dest), need_gb)
        except core.DiskGuardError as e:
            await _show(_plan_html(plan, disk, f"REFUSED: {e}"))
            raise
        await _show(_plan_html(plan, disk, f"downloading {need_gb:.1f} GB..."))
        t = time.time()
        await asyncio.to_thread(core.download_guarded, REPO, dest, token, todo, _log,
                                30, plan.revision)
        freed = core.strip_staging(dest)
        _log(f"[download] done in {(time.time() - t) / 60:.1f} min; dropped {freed:.1f}GB of partials")
    still = core.missing_files(plan, dest)
    if still:
        raise RuntimeError(f"{len(still)} files still missing after download, e.g. {still[:3]}")
    core.write_marker(dest, plan)
    os.system(f"chmod -R a+rwX {dest}")
    disk = core.disk_status(str(dest))
    ref = core.weights_ref(dest, WEIGHTS_HOST_DIR)
    await _show(_plan_html(plan, disk, f"ready: {ref.size_gb:.1f} GB at {ref.path} "
                                       f"(host: {ref.host_path}), revision {ref.revision[:10]}"))
    _log(f"[download] {ref}")
    return ref


# ─────────────────────────────────────────────────────────────────────────────
# generate
# ─────────────────────────────────────────────────────────────────────────────

def _resolve(weights: LTXWeights | None) -> LTXWeights:
    if weights is not None and not weights.ready:
        raise ValueError("that LTXWeights came from a dry run; run download_weights for real")
    return weights or core.weights_ref(WEIGHTS_DIR, WEIGHTS_HOST_DIR)

def _duration_chart(clips: list[core.Clip], lo: float, hi: float) -> str:
    rows = ""
    for c in clips:
        if not c.duration:
            continue
        raw = c.duration["raw_seconds"]
        got = c.num_frames / c.fps
        rows += (f"<tr><td><b>{core.esc(c.name)}</b></td>"
                 f"<td style='width:420px'><div class='bar' style='width:{min(100, 100 * raw / hi):.0f}%'></div></td>"
                 f"<td>{raw:.2f}s predicted</td><td>{c.num_frames} frames = {got:.2f}s</td></tr>")
    if not rows:
        return ""
    return (f"<h2>What the duration head chose</h2><div class='m'>num_frames was left unset; "
            f"the head read each caption and predicted a length, clamped to [{lo:.0f}s, {hi:.0f}s] "
            f"and snapped to the VAE's 8k+1 frame grid. Prompts are listed shortest-sounding first.</div>"
            f"<table>{rows}</table>")


def _report(title: str, sub: str, sections: list[tuple[str, str, list, list]],
            lo: float, hi: float, footer: str = "") -> str:
    body = ""
    for heading, blurb, done, pending in sections:
        cards = "".join(core.clip_card(c) for c in done)
        cards += "".join(core.pending_card(n, p, s) for n, p, s in pending)
        if heading.startswith("Duration"):
            body += _duration_chart(done, lo, hi)
        body += f"<h2>{core.esc(heading)}</h2><div class='m'>{blurb}</div><div class='grid'>{cards}</div>"
    return core.page(title, sub, body + footer)


SUITE_BLURB = {
    "duration": "Duration head: same settings, <b>num_frames unset</b>. Does an instant get a "
                "short clip and a slow process a long one?",
    "audio": "Joint audio+video: picture and sound come out of one denoise. Unmute; check "
             "the hit lands on the frame where it happens.",
}


@gpu_env.task(report=True, retries=0)
async def showcase(
    weights: LTXWeights | None = None,
    suite: str = "all",
    seed: int = 42,
    width: int = 960,
    height: int = 544,
    audio_seconds: float = 5.0,
    min_seconds: float = 1.0,
    max_seconds: float = 8.0,
    enhance: bool = False,
) -> flyte.io.Dir:
    """Load LTX-2.5 once and run the chosen suite(s). Returns the mp4s + metadata.

    `weights` is download_weights' output. Leave it out to use whatever is already
    downloaded (it is resolved from the cache's completion marker).
    """
    import torch

    weights = _resolve(weights)
    staged = core.verify_staged(weights.path)
    if enhance and not staged["enhancer"]:
        raise ValueError("enhance=True needs the prompt enhancer: run `download_weights --with_enhancer`")
    names = list(P.SUITES) if suite == "all" else [s.strip() for s in suite.split(",")]
    for n in names:
        if n not in P.SUITES:
            raise ValueError(f"unknown suite {n!r}; pick from {list(P.SUITES)} or 'all'")

    budget = core.cap_memory(_log)
    sub = (f"{weights.repo}@{weights.revision[:10]} · distilled, 8 steps, guidance off · {width}x{height} @24fps · seed {seed} · "
           f"weights {staged['gb']:.0f}GB staged · memory cap {budget['budget_gib']:.0f}GiB")
    await _show(core.page("LTX-2.5 showcase", sub + " · loading the 22B model...", ""))

    pipe, _warm = core.get_pipeline(weights.path, with_enhancer=enhance,
                              budget_gib=budget["budget_gib"], log=_log)
    load_peak = core.peak_gb()
    probe = core.DurationProbe(pipe)
    out = Path(tempfile.mkdtemp(prefix="ltx25_"))
    done: dict[str, list[core.Clip]] = {n: [] for n in names}

    def sections(current: str = ""):
        res = []
        for n in names:
            todo = [(k, p, "generating..." if k == current else "queued")
                    for k, p in P.SUITES[n] if k not in {c.name for c in done[n]}]
            res.append((n.capitalize(), SUITE_BLURB[n], done[n], todo))
        return res

    lo, hi = min_seconds, max_seconds
    for n in names:
        for key, prompt in P.SUITES[n]:
            await _show(_report("LTX-2.5 showcase", sub, sections(key), lo, hi))
            nf = None if n == "duration" else int(round(audio_seconds * 24 / 8)) * 8 + 1
            try:
                clip, _, _ = core.generate(
                    pipe, prompt, name=key, seed=seed, width=width, height=height,
                    num_frames=nf, min_s=lo, max_s=hi, enhance=enhance, out_dir=out,
                    probe=probe, log=_log)
            except torch.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                clip = core.Clip(name=key, prompt=prompt, seed=seed, width=width, height=height,
                                 num_frames=0, fps=24, gen_seconds=0, peak_gb=core.peak_gb(),
                                 note=f"OOM: {str(e)[:200]}")
            done[n].append(clip)

    clips = [c for n in names for c in done[n]]
    (out / "clips.json").write_text(json.dumps(
        {"weights": core.asdict(weights), "clips": [c.meta() for c in clips]}, indent=1))
    ok = [c for c in clips if c.num_frames]
    footer = (f"<h2>Run</h2><table>"
              f"<tr><td>weights resident after load</td><td>{load_peak:.1f} GB</td></tr>"
              f"<tr><td>peak during generation</td><td>{max((c.peak_gb for c in ok), default=0):.1f} GB</td></tr>"
              f"<tr><td>clips</td><td>{len(ok)} ok / {len(clips)}</td></tr>"
              f"<tr><td>video made</td><td>{sum(c.num_frames / c.fps for c in ok):.1f}s in "
              f"{sum(c.gen_seconds for c in ok) / 60:.1f} min</td></tr></table>")
    await _show(_report("LTX-2.5 showcase", sub, sections(), lo, hi, footer))
    return await flyte.io.Dir.from_local(str(out))


@gpu_env.task(report=True, retries=0)
async def one(prompt: str, weights: LTXWeights | None = None, seconds: float = 0.0, seed: int = 42, width: int = 960,
              height: int = 544, enhance: bool = False) -> flyte.io.File:
    """One clip. seconds=0 lets the duration head choose the length."""
    weights = _resolve(weights)
    staged = core.verify_staged(weights.path)
    budget = core.cap_memory(_log)
    await _show(core.page("LTX-2.5", core.esc(prompt), "loading..."))
    pipe, _warm = core.get_pipeline(weights.path, with_enhancer=enhance and staged["enhancer"],
                              budget_gib=budget["budget_gib"], log=_log)
    probe = core.DurationProbe(pipe)
    nf = None if seconds <= 0 else int(round(seconds * 24 / 8)) * 8 + 1
    out = Path(tempfile.mkdtemp(prefix="ltx25_"))
    clip, _, _ = core.generate(pipe, prompt, name="clip", seed=seed, width=width,
                               height=height, num_frames=nf, enhance=enhance,
                               out_dir=out, probe=probe, log=_log)
    await _show(core.page("LTX-2.5", f"{REPO} · distilled 8 steps",
                          f"<div class='grid'>{core.clip_card(clip)}</div>"))
    return await flyte.io.File.from_local(clip.mp4)


@orch_env.task
async def main(suite: str = "all", with_enhancer: bool = False, seed: int = 42) -> flyte.io.Dir:
    """download_weights (no-op once downloaded) then showcase."""
    weights = await download_weights(with_enhancer=with_enhancer)
    log.info(f"weights: {weights}")
    return await showcase(weights=weights, suite=suite, seed=seed, enhance=with_enhancer)


if __name__ == "__main__":
    flyte.init_from_config()
    r = flyte.run(download_weights, dry_run=True)
    print(r.url)


@gpu_env.task(report=True, retries=0)
async def bench_load(weights: LTXWeights | None = None, seed: int = 42) -> str:
    """Time the per-component fast loader, then prove the result still renders a clip."""
    weights = _resolve(weights)
    core.verify_staged(weights.path)
    core.cap_memory(_log)
    pipe, times = core.load_pipeline_fast(weights.path, log=_log)
    probe = core.DurationProbe(pipe)
    out = Path(tempfile.mkdtemp(prefix="bench_"))
    clip, _, _ = core.generate(pipe, P.DURATION[0][1], name="pop", seed=seed, width=960,
                               height=544, num_frames=None, out_dir=out, probe=probe, log=_log)
    rows = "".join(f"<tr><td>{k}</td><td>{v:.1f}s</td></tr>" for k, v in times.items())
    await _show(core.page("Load benchmark", "per-component load straight to cuda vs 378s baseline",
                          f"<table>{rows}</table><div class='grid'>{core.clip_card(clip)}</div>"))
    return json.dumps({**{k: round(v, 1) for k, v in times.items()},
                       "pop_frames": clip.num_frames, "baseline_s": 378})
