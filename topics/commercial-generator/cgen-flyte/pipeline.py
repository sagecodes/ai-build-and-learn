"""End-to-end TV spot: LTX-2.5 shots + ACE-Step music bed + Qwen3-TTS voiceover, mixed.

    flyte run pipeline.py produce --concept_name kite
    flyte run pipeline.py produce --brief "a sock that never loses its pair"
    flyte run pipeline.py write_board --brief "..."    # draft only, returns board JSON
    flyte run pipeline.py produce --board_json "$(cat my_board.json)"
    flyte run pipeline.py stage_models            # one-off: pull the audio models

Shape in the Flyte UI:

    produce (CPU) ── write_board    (GPU, Gemma-4)    only when given a --brief
                  ├─ stage_models (no-op once staged)
                  ├─ voice          (GPU, Qwen3-TTS)  every VO line -> wavs
                  ├─ music          (GPU, ACE-Step)   one instrumental bed
                  ├─ shot 01 ...    (GPU, LTX-2.5)    one task per shot
                  └─ mix            (CPU, ffmpeg)     stitch + duck + loudnorm -> final.mp4

Everything GPU asks for the box's one GPU, so Kubernetes runs them one at a time.

The refine loop: every piece is cached on ITS inputs only (see board.py), so editing
one shot's prompt, or rerolling its seed, and producing again re-renders that one
shot (~2 min) and re-mixes; the other shots, the music and the voice are cache hits.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import flyte
import flyte.io
import flyte.report

import audio_core as ac
import ltx_core as core
from board import VO_LEAD_IN, Board, Shot, board_from_llm, concept, writer_messages
from config import (
    AUDIO_MODELS_GB,
    AUDIO_REPOS,
    HF_CACHE_MOUNT,
    LTX_DIR,
    MUSIC_REPO,
    VOICE_REPO,
    VOICES,
    mix_env,
    music_env,
    orch_env,
    stage_env,
    video_env,
    voice_env,
    writer_env,
)

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
log = logging.getLogger(__name__)

# Version-pinned caches: editing the report or the mix must never re-render media.
# Bump a version only when that piece's RENDER code changes.
SHOT_CACHE = flyte.Cache(behavior="override", version_override="cgen-shot-v1")
VOICE_CACHE = flyte.Cache(behavior="override", version_override="cgen-voice-v1")
MUSIC_CACHE = flyte.Cache(behavior="override", version_override="cgen-music-v1")


# ─────────────────────────────────────────────────────────────────────────────
# Staging
# ─────────────────────────────────────────────────────────────────────────────

@stage_env.task
async def stage_models() -> str:
    """Pull ACE-Step + Qwen3-TTS into the hostPath hub cache (no-op when already there),
    and check the LTX weights that ltx25-flyte staged."""
    core.verify_staged(LTX_DIR)
    hub = Path(HF_CACHE_MOUNT) / "hub"
    hub.mkdir(parents=True, exist_ok=True)
    todo = [r for r in AUDIO_REPOS if not ac.is_cached(r)]
    if todo:
        core.check_disk_preflight(str(hub), AUDIO_MODELS_GB)
    out = {}
    for repo in AUDIO_REPOS:   # serial: parallel HF pulls stall on this uplink
        out[repo] = ac.stage_repo(repo, hub, os.environ.get("HF_TOKEN"), log=log.info)
    return json.dumps(out)


# ─────────────────────────────────────────────────────────────────────────────
# The writer: master prompt -> storyboard JSON
# ─────────────────────────────────────────────────────────────────────────────

@writer_env.task(retries=1)
async def write_board(brief: str, shots: int = 6, seconds: int = 24, seed: int = 0) -> str:
    """Draft a whole board (shots, voiceover, music, voice) from one master prompt.

    Uses LTX-2.5's prompt enhancer, a small Gemma-4 that ships with the LTX weights
    to write video prompts (stage it once: ltx25-flyte `download_weights
    --with_enhancer`, ~10GB). NOT the text encoder: that is also a 48-layer Gemma-4
    with a tied LM head, but generating from it gives letter soup ("SKNYIFCWPDAE..."),
    it is tuned as an encoder only. Not cached on purpose: pressing the button again
    should give a new draft. Returns the board as JSON."""
    import torch
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    core.verify_staged(LTX_DIR)
    t = time.time()
    tok = AutoTokenizer.from_pretrained(f"{LTX_DIR}/tokenizer")
    if not Path(f"{LTX_DIR}/prompt_enhancer/config.json").exists():
        raise FileNotFoundError("the LTX prompt enhancer is not staged; run ltx25-flyte "
                                "`flyte run pipeline.py download_weights --with_enhancer`")
    model = Gemma4ForConditionalGeneration.from_pretrained(
        f"{LTX_DIR}/prompt_enhancer", dtype=torch.bfloat16, device_map="cuda", disable_mmap=True)
    log.info(f"[writer] Gemma-4 loaded in {time.time() - t:.0f}s")
    msgs = writer_messages(brief, shots, seconds, VOICES)
    last_err = ""
    for attempt in range(3):
        torch.manual_seed(seed * 10 + attempt if seed else int(time.time()) + attempt)
        try:
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                          return_dict=True).to("cuda")
        except Exception:   # templates that want typed content parts
            typed = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
                     for m in msgs]
            ids = tok.apply_chat_template(typed, add_generation_prompt=True, return_tensors="pt",
                                          return_dict=True).to("cuda")
        t = time.time()
        out = model.generate(**ids, max_new_tokens=2000, do_sample=True, temperature=0.8,
                             top_p=0.95)
        text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        log.info(f"[writer] draft {attempt + 1} in {time.time() - t:.0f}s:\n{text}")
        try:
            b = board_from_llm(text, VOICES)
            for w in b.warnings():
                log.warning(f"[writer] {w}")
            return b.to_json()
        except (ValueError, json.JSONDecodeError) as e:
            last_err = str(e)
            log.warning(f"[writer] unusable draft ({e}); retrying")
    raise RuntimeError(f"the writer produced no usable storyboard in 3 tries: {last_err}")


# ─────────────────────────────────────────────────────────────────────────────
# Video: one LTX-2.5 shot per task
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ShotOut:
    num_frames: int = 0
    load_seconds: float = 0.0
    render_seconds: float = 0.0
    peak_gb: float = 0.0
    audio_rms: float = 0.0
    mp4: flyte.io.File | None = None


def _frames_for(seconds: float, fps: float = 24.0) -> int:
    return int(round(seconds * fps / 8)) * 8 + 1   # the VAE's 8k+1 grid


@video_env.task(report=True, retries=1, cache=SHOT_CACHE)
async def render_shot(prompt: str, seconds: float, seed: int = 7,
                      width: int = 960, height: int = 544) -> ShotOut:
    """One shot. `prompt` already carries the style bible. No title or index here on
    purpose: they are not in the cache key, so reordering shots is free."""
    core.verify_staged(LTX_DIR)
    await flyte.report.replace.aio(core.page("Shot", core.esc(prompt), "loading LTX-2.5..."))
    await flyte.report.flush.aio()
    core.cap_memory(log.info)
    t = time.time()
    pipe, _ = core.load_pipeline_fast(LTX_DIR, log=log.info)
    load_s = time.time() - t
    work = Path(tempfile.mkdtemp(prefix="shot_"))
    clip, _, audio = core.generate(pipe, prompt, name="shot", seed=seed, width=width,
                                   height=height, num_frames=_frames_for(seconds),
                                   out_dir=work, log=log.info)
    out = ShotOut(num_frames=clip.num_frames, load_seconds=load_s, render_seconds=clip.gen_seconds,
                  peak_gb=clip.peak_gb,
                  audio_rms=ac.rms(audio.numpy()) if audio is not None else 0.0,
                  mp4=await flyte.io.File.from_local(clip.mp4))
    await flyte.report.replace.aio(core.page(
        "Shot", f"load {load_s:.0f}s · render {clip.gen_seconds:.0f}s",
        f"<div class='grid'>{core.clip_card(clip)}</div>"))
    await flyte.report.flush.aio()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Voice + music
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class VoiceOut:
    shot_index: list[int] = field(default_factory=list)     # 1-based shot each line belongs to
    seconds: list[float] = field(default_factory=list)
    wavs: list[flyte.io.File] = field(default_factory=list)
    load_seconds: float = 0.0


@voice_env.task(report=True, retries=1, cache=VOICE_CACHE)
async def voice(lines: list[str], speaker: str, delivery: str, seed: int = 7) -> VoiceOut:
    """Every voiceover line in one task (one model load). `lines[i]` belongs to shot i+1;
    empty lines are skipped."""
    t = time.time()
    model = ac.load_voice(VOICE_REPO)
    out = VoiceOut(load_seconds=time.time() - t)
    work = Path(tempfile.mkdtemp(prefix="vo_"))
    head = (f"<h2>Voiceover: {core.esc(speaker)}</h2><div class='m'>Qwen3-TTS 1.7B CustomVoice · "
            f"delivery: “{core.esc(delivery)}” · seed {seed} · model load {out.load_seconds:.0f}s</div>")
    cards: list[str] = []
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        a, sr = ac.speak(model, line.strip(), speaker=speaker, instruct=delivery, seed=seed)
        p = work / f"vo_{i:02d}.wav"
        ac.write_wav(p, a, sr)
        log.info(f"[voice] shot {i}: {a.size / sr:.2f}s  {line!r}")
        out.shot_index.append(i)
        out.seconds.append(round(a.size / sr, 3))
        out.wavs.append(await flyte.io.File.from_local(str(p)))
        cards.append(ac.audio_card(f"shot {i}: “{line.strip()}”", p, a, sr,
                                   [f"{a.size / sr:.2f}s", f"{len(line.split()) / max(a.size / sr, 0.1):.1f} words/s"]))
        await flyte.report.replace.aio(_audio_page(head, cards))
        await flyte.report.flush.aio()
    return out


def _audio_page(head: str, cards: list[str]) -> str:
    return f"<style>{ac.AUDIO_CSS}</style>{head}{''.join(cards)}"


@dataclass
class MusicOut:
    seconds: float = 0.0
    load_seconds: float = 0.0
    render_seconds: float = 0.0
    wav: flyte.io.File | None = None


@music_env.task(report=True, retries=1, cache=MUSIC_CACHE)
async def music(caption: str, seconds: int, bpm: int = 0, seed: int = 7) -> MusicOut:
    """One instrumental bed, the length of the whole spot."""
    p = Path(tempfile.mkdtemp(prefix="music_")) / "music.wav"
    await flyte.report.replace.aio(f"<style>{ac.AUDIO_CSS}</style><h2>Music bed</h2>"
                                   f"<div class='m'>rendering: {core.esc(caption)}</div>")
    await flyte.report.flush.aio()
    st = ac.render_music(MUSIC_REPO, caption, seconds, bpm=bpm, seed=seed, out=p, log=log.info)
    audio, sr = ac.read_wav(p)
    repro = (f"flyte run pipeline.py music --caption {json.dumps(caption)} --seconds {seconds} "
             f"--bpm {bpm} --seed {seed}")
    await flyte.report.replace.aio(
        f"<style>{ac.AUDIO_CSS}</style><h2>Music bed</h2>"
        + ac.audio_card(caption, p, audio, sr,
                        [f"{st['seconds']:.1f}s", f"{bpm} bpm" if bpm else "bpm: model's choice",
                         f"seed {seed}", "ACE-Step 1.5 XL sft", "50 steps · cfg 7 · shift 3",
                         "instrumental (empty lyrics)", f"load {st['load_s']:.0f}s",
                         f"render {st['render_s']:.0f}s"])
        + f"<details><summary>reproduce</summary><pre>{core.esc(repro)}</pre></details>")
    await flyte.report.flush.aio()
    return MusicOut(seconds=st["seconds"], load_seconds=st["load_s"],
                    render_seconds=st["render_s"], wav=await flyte.io.File.from_local(str(p)))


# ─────────────────────────────────────────────────────────────────────────────
# Mix
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MixOut:
    final: flyte.io.File
    folder: flyte.io.Dir
    manifest: str


@mix_env.task
async def mix(board_json: str, shots: list[ShotOut], vo: VoiceOut, bed: MusicOut | None) -> MixOut:
    """Stitch the shots, lay the voice on the shot timeline, duck the music under it,
    loudness-normalise to -16 LUFS. Writes one flat folder with every piece."""
    b = Board.from_json(board_json)
    out = Path(tempfile.mkdtemp(prefix="spot_"))
    clips = []
    for i, s in enumerate(shots, 1):
        clips.append(Path(await s.mp4.download(str(out / f"shot_{i:02d}.mp4"))))
    stitched = out / "stitched.mkv"
    durs = ac.stitch(clips, stitched)
    total = sum(durs)

    vo_paths, vo_len = {}, {}
    for i, secs, f in zip(vo.shot_index, vo.seconds, vo.wavs):
        vo_paths[i] = Path(await f.download(str(out / f"vo_{i:02d}.wav")))
        vo_len[i] = secs
    starts = ac.schedule_vo(durs, vo_len, VO_LEAD_IN)

    bed_path = None
    if bed is not None and bed.wav is not None:
        bed_path = Path(await bed.wav.download(str(out / "music.wav")))

    final = out / "final.mp4"
    ac.mix(stitched, bed_path, vo_paths, starts, total, final,
           ambience=b.ambience, music_level=b.music_level)
    stitched.unlink()

    t, timeline = 0.0, []
    for i, (s, d) in enumerate(zip(b.shots, durs), 1):
        timeline.append({"shot": i, "title": s.title, "start": round(t, 3), "seconds": round(d, 3),
                         "vo": s.vo, "vo_start": round(starts[i], 3) if i in starts else None,
                         "vo_seconds": vo_len.get(i)})
        t += d
    man = ac.manifest(brand=b.brand, total_seconds=round(total, 3), timeline=timeline,
                      spills=[x["shot"] for x in timeline if x["vo_start"] is not None
                              and x["vo_start"] + x["vo_seconds"] > x["start"] + x["seconds"]])
    (out / "manifest.json").write_text(man)
    (out / "board.json").write_text(board_json)
    return MixOut(final=await flyte.io.File.from_local(str(final)),
                  folder=await flyte.io.Dir.from_local(str(out)), manifest=man)


# ─────────────────────────────────────────────────────────────────────────────
# The workflow
# ─────────────────────────────────────────────────────────────────────────────

_COLOURS = ["#c98a4b", "#4a7bd0", "#6b8f71", "#a35d6a", "#7a6fb0", "#d9a13b", "#3b9a9a", "#8a5a3b"]
_CSS_EXTRA = """
.tl{position:relative;height:46px;margin:8px 0 2px}
.tl .seg{position:absolute;top:0;height:24px;color:#fff;font-size:11px;padding:4px;overflow:hidden;
 white-space:nowrap;box-sizing:border-box;border-right:1px solid #111}
.tl .vo{position:absolute;top:28px;height:14px;background:#f2f2f2;border:1px solid #999;border-radius:7px;
 font-size:9px;overflow:hidden;white-space:nowrap;padding:0 4px;color:#222}
.vol{font-style:italic;color:#333;margin:4px 0}
audio{width:100%}
"""


def _timeline(b: Board, man: dict | None) -> str:
    if man:
        rows, total = man["timeline"], man["total_seconds"]
    else:  # planned, before the mix
        t, rows = 0.0, []
        for i, s in enumerate(b.shots, 1):
            rows.append({"shot": i, "title": s.title, "start": t, "seconds": float(s.seconds),
                         "vo": s.vo, "vo_start": None, "vo_seconds": None})
            t += float(s.seconds)
        total = t
    total = total or 1
    html = []
    for r in rows:
        html.append(f"<div class='seg' style='left:{100 * r['start'] / total:.2f}%;"
                    f"width:{100 * r['seconds'] / total:.2f}%;background:{_COLOURS[(r['shot'] - 1) % 8]}'>"
                    f"{r['shot']:02d} {core.esc(r['title'])}</div>")
        if r.get("vo_start") is not None:
            html.append(f"<div class='vo' title='{core.esc(r['vo'])}' style='left:{100 * r['vo_start'] / total:.2f}%;"
                        f"width:{100 * r['vo_seconds'] / total:.2f}%'>🗣 {core.esc(r['vo'])}</div>")
    return f"<div class='tl'>{''.join(html)}</div>"


def _shot_card(i: int, s: Shot, res: ShotOut | None, uri: str, vo_uri: str, state: str) -> str:
    player = f'<video controls loop playsinline preload="metadata" src="{uri}"></video>' if uri else ""
    tags = ""
    if res is not None:
        tags = (f"<span class='tag'>{res.num_frames / 24:.1f}s</span>"
                f"<span class='tag'>load {res.load_seconds:.0f}s</span>"
                f"<span class='tag'>render {res.render_seconds:.0f}s</span>"
                f"<span class='tag'>seed {s.seed}</span>")
    vo = ""
    if s.vo:
        vo = f"<div class='vol'>🗣 “{core.esc(s.vo)}”</div>"
        if vo_uri:
            vo += f'<audio controls preload="none" src="{vo_uri}"></audio>'
    return (f"<div class='card'>{player}<div class='p'><b>{i:02d} {core.esc(s.title)}</b> "
            f"{core.esc(s.prompt)}</div>{vo}<div class='m'>{tags or core.esc(state)}</div></div>")


@orch_env.task(report=True)
async def produce(board_json: str = "", concept_name: str = "kite", brief: str = "") -> flyte.io.Dir:
    """Storyboard in, finished spot out. Returns a folder: final.mp4, shot_XX.mp4,
    vo_XX.wav, music.wav, board.json, manifest.json (the studio reads it back).

    Board source, first match wins: board_json, then brief (the LLM writes the board),
    then the named concept."""
    if board_json.strip():
        b = Board.from_json(board_json)
    elif brief.strip():
        b = Board.from_json(await write_board(brief))
    else:
        b = concept(concept_name)
    board_json = b.to_json()
    for w in b.warnings():
        log.warning(f"[board] {w}")

    shot_media: dict[int, tuple[ShotOut, str]] = {}
    vo_uris: dict[int, str] = {}
    music_uri = ""
    status = {"voice": "queued", "music": "queued"}
    hero, man = "", None
    work = Path(tempfile.mkdtemp(prefix="produce_"))

    def page(note: str) -> str:
        cards = "".join(
            _shot_card(i, s, shot_media.get(i, (None, ""))[0], shot_media.get(i, (None, ""))[1],
                       vo_uris.get(i, ""), "rendering / queued")
            for i, s in enumerate(b.shots, 1))
        warn = "".join(f"<div class='m bad'>⚠ {core.esc(w)}</div>" for w in b.warnings())
        bed = (f'<audio controls preload="none" src="{music_uri}"></audio>' if music_uri
               else f"<div class='m'>{status['music']}</div>")
        meta = (f"<div class='m'><b>style bible</b>: {core.esc(b.style)}</div>"
                f"<div class='m'><b>voice</b>: {core.esc(b.voice)} · {core.esc(b.voice_style)} "
                f"({status['voice']})</div>"
                f"<div class='m'><b>music</b>: {core.esc(b.music)}"
                f"{f' · {b.bpm} bpm' if b.bpm else ''} · {b.music_seconds}s</div>{bed}")
        return (f"<style>{_CSS_EXTRA}</style>"
                + core.page(f"{b.brand}: TV spot", f"{core.esc(b.logline)} · {note}",
                            hero + _timeline(b, man) + warn + meta
                            + f"<h2>Storyboard</h2><div class='grid'>{cards}</div>"))

    async def show(note: str):
        await flyte.report.replace.aio(page(note))
        await flyte.report.flush.aio()

    await show("staging models")
    await stage_models()
    await show(f"rendering {len(b.shots)} shots + voice + music")

    t0 = time.time()

    async def tagged(role, coro):
        try:
            return role, await coro, ""
        except Exception as e:      # one failed piece must not lose the others
            return role, None, f"{role}: {e}"[:400]

    jobs = [tagged("voice", voice([s.vo for s in b.shots], b.voice, b.voice_style, b.voice_seed)),
            tagged("music", music(b.music, b.music_seconds, b.bpm, b.music_seed))]
    jobs += [tagged(i, render_shot.override(short_name=f"shot {i:02d} {s.title}")(
                 b.full_prompt(s), float(s.seconds), int(s.seed), b.width, b.height))
             for i, s in enumerate(b.shots, 1)]
    results: dict = {}
    failed = []
    for fut in asyncio.as_completed(jobs):
        role, r, err = await fut
        if err:
            failed.append(err)
            log.warning(f"piece failed: {err}")
            if role in status:
                status[role] = "FAILED"
            await show(f"{role} failed")
            continue
        results[role] = r
        if role == "voice":
            for i, f in zip(r.shot_index, r.wavs):
                vo_uris[i] = ac.audio_data_uri(Path(await f.download(str(work / f"vo{i:02d}.wav"))), 96)
            status["voice"] = f"{len(r.wavs)} lines, {sum(r.seconds):.1f}s"
        elif role == "music":
            music_uri = ac.audio_data_uri(Path(await r.wav.download(str(work / "music.wav"))))
            status["music"] = f"{r.seconds:.1f}s"
        else:
            local = Path(await r.mp4.download(str(work / f"{role:02d}.mp4")))
            shot_media[role] = (r, core.video_data_uri(local)[0])
        n = sum(1 for k in results if isinstance(k, int))
        await show(f"{n}/{len(b.shots)} shots · voice {status['voice']} · music {status['music']}")

    missing = [i for i in range(1, len(b.shots) + 1) if i not in results]
    if missing or "voice" not in results:
        await show(f"failed: missing shots {missing}" + ("" if "voice" in results else ", voice"))
        raise RuntimeError(f"missing shots {missing}; errors: {failed}")

    await show("mixing")
    m = await mix(board_json, [results[i] for i in range(1, len(b.shots) + 1)],
                  results["voice"], results.get("music"))
    man = json.loads(m.manifest)
    final = Path(await m.final.download(str(work / "final.mp4")))
    uri, note = core.video_data_uri(final)
    spills = man.get("spills") or []
    hero = (f"<h2>The spot ({man['total_seconds']:.1f}s)</h2>"
            + (f'<video controls playsinline preload="metadata" src="{uri}"></video>' if uri
               else f"<div class='m bad'>{core.esc(note)}</div>")
            + f"<div class='m'>wall clock {(time.time() - t0) / 60:.1f} min"
            + ("" if "music" in results else " · <b>no music</b> (the music task failed)")
            + (f" · voice spills past shot(s) {spills}" if spills else "") + "</div>")
    await show("done")
    log.info("manifest: " + m.manifest)
    return m.folder
