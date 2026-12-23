"""The Flyte-free engine room: load ACE Music V1 Flash once, render takes, build a report.

Flash is not one model but three in a relay, each in its own resident worker process
started by `acemusic.pipeline.Pipeline`:

    LM (vLLM)  -> plan (bpm, key, metre, length, rewritten caption), then music tokens
    DiT        -> tokens to latents, one 30.72s window at a time
    decoder    -> latents to 48kHz stereo

`acemusic.generate` (the upstream CLI) builds a Pipeline per song and tears it down.
Here one Pipeline serves every take in the task, so worker startup (vLLM's compile and
CUDA-graph capture, the DiT load) is paid once and the later takes show the model's
real speed. Everything the report says about time comes from the session's own
events.jsonl, not from timers wrapped around the call.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 48000
TOKENS_PER_SECOND = 25          # music tokens per second of audio: the real-time line
MAX_EMBED_BYTES = 9_000_000


# ── Weights ──────────────────────────────────────────────────────────────────────

def resolve_models(repo: str, patterns: list[str]) -> str:
    """The snapshot directory. A no-op resolve when the shared cache is staged."""
    from huggingface_hub import snapshot_download

    t = time.time()
    path = snapshot_download(repo, allow_patterns=patterns, max_workers=2)
    print(f"[flash] weights at {path} ({time.time() - t:.1f}s to resolve)", flush=True)
    return path


# ── One engine, many takes ───────────────────────────────────────────────────────

@dataclass
class Take:
    seed: int
    pinned: dict = field(default_factory=dict)       # plan values we forced (bpm/key/metre)
    wav: str = ""
    error: str = ""
    plan: dict = field(default_factory=dict)          # what the LM decided before any music
    audio_seconds: float = 0.0
    timings: dict = field(default_factory=dict)
    session_dir: str = ""


class FlashEngine:
    """The three workers, started on first use and reused for every take."""

    def __init__(self, models: str, out_root: str | Path, drafter: bool = False):
        from acemusic.backend import add_model_arguments, worker_commands
        from acemusic.host.logging_setup import configure
        from acemusic.pipeline import Pipeline

        configure("cli")
        self.root = Path(out_root)
        self.root.mkdir(parents=True, exist_ok=True)
        parser = argparse.ArgumentParser()
        add_model_arguments(parser)
        argv = ["--models", models, "--backend", "pytorch", "--lm-backend", "vllm"]
        if drafter:
            argv += ["--drafter", str(Path(models) / "drafter")]
        self.args = parser.parse_args(argv)
        self.pipeline = Pipeline(worker_commands(self.args), self.root / "logs")

    def render(self, caption: str, lyrics: str, seed: int, duration: float | None,
               overrides: dict | None = None) -> Take:
        from acemusic.audio_output import committed_pcm, write_wav
        from acemusic.options import validate_options
        from acemusic.session import Session

        options = validate_options(dict(
            caption=caption, lyrics=lyrics, seed=seed, duration=duration,
            abc=False, music=True, score=None, cfg_scale=1,
            fixed_window=True, streaming=True, **(overrides or {}),
        ))
        session = Session(self.root, options)
        take = Take(seed=seed, pinned=dict(overrides or {}), session_dir=str(session.directory))
        wall = time.time()
        try:
            self.pipeline.run(session)
        except Exception as e:  # a worker crash: record it, keep the other takes
            take.error = f"{type(e).__name__}: {e}"
        take.timings["wall"] = time.time() - wall
        if session.status != "complete":
            msg = next((ev.get("message", "") for ev in reversed(session.events)
                        if ev["event"] == "error"), "")
            take.error = take.error or f"generation {session.status}: {msg} (logs: {self.root / 'logs'})"
            return take
        audio = committed_pcm(session.pcm)
        wav = session.directory / "music.wav"
        write_wav(audio, wav)                 # upstream's -16 LUFS export, 24-bit
        take.wav = str(wav)
        take.audio_seconds = len(audio) / SAMPLE_RATE
        take.plan, timings = summarize_events(session.events)
        take.timings.update(timings)
        return take

    def close(self):
        self.pipeline.close()


def summarize_events(events: list[dict]) -> tuple[dict, dict]:
    """(plan, timings) from a finished session's event stream."""
    plan: dict = {}
    t: dict = {}
    plan_s = plan_tok = 0.0
    for ev in events:
        kind = ev["event"]
        if kind == "metadata":
            plan = dict(ev.get("metadata") or {})
        elif kind == "lm_progress" and "startup" not in t:
            # The first LM event lands once the workers are up: on the first take of a
            # task this is mostly vLLM compile + graph capture, later takes ~0.
            t["startup"] = ev["elapsed"]
        elif kind == "stage_end" and ev.get("stage") == "plan":
            plan_s += ev.get("seconds", 0.0)
            plan_tok += ev.get("tokens", 0)
        elif kind == "stage_end" and ev.get("stage") == "music":
            t["music_tokens"] = ev.get("tokens", 0)
            t["music_s"] = ev.get("seconds", 0.0)
        elif kind == "first_pcm":
            t["first_audio"] = ev["elapsed"]
        elif kind == "dit":
            t["dit_s"] = t.get("dit_s", 0.0) + ev.get("seconds", 0.0)
            t["dit_windows"] = t.get("dit_windows", 0) + 1
        elif kind == "decoder":
            t["decoder_s"] = t.get("decoder_s", 0.0) + ev.get("seconds", 0.0)
        elif kind == "status" and ev.get("status") == "complete":
            t["total"] = ev["elapsed"]
    t["plan_s"] = plan_s
    t["plan_tokens"] = plan_tok
    if t.get("music_s"):
        t["tok_per_s"] = t["music_tokens"] / t["music_s"]
    return plan, t


# ── Audio helpers (same recipe as the ACE-Step demo) ─────────────────────────────

def _encode_chunked(data: np.ndarray, fmt: str, sub: str) -> bytes:
    """Write in ~5s slices: ONE big sf.write() to Vorbis SIGSEGVs past ~30s of audio."""
    buf = io.BytesIO()
    channels = 1 if data.ndim == 1 else int(data.shape[1])
    step = SAMPLE_RATE * 5
    with sf.SoundFile(buf, "w", samplerate=SAMPLE_RATE, channels=channels, format=fmt, subtype=sub) as f:
        for i in range(0, len(data), step):
            f.write(data[i:i + step])
    return buf.getvalue()


def audio_data_uri(audio: np.ndarray) -> tuple[str, str]:
    """(uri, note): stereo OGG, then a mono downmix if a long song is over budget."""
    for data, note in ((audio, ""), (audio.mean(axis=1), "player is a mono downmix (stereo was over the embed budget)")):
        raw = _encode_chunked(np.ascontiguousarray(data), "OGG", "VORBIS")
        if len(raw) <= MAX_EMBED_BYTES:
            return "data:audio/ogg;base64," + base64.b64encode(raw).decode(), note
    return "", f"OGG is {len(raw) / 1e6:.1f} MB, over the embed budget; download the wav from the task outputs"


def waveform_spectrogram_png(audio: np.ndarray) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mono = audio.mean(axis=1)
    t = np.arange(mono.size) / SAMPLE_RATE
    fig, (aw, asp) = plt.subplots(2, 1, figsize=(9, 2.8), dpi=110, gridspec_kw={"height_ratios": [1, 1.5]})
    aw.fill_between(t, mono, -mono, linewidth=0, color="#b91c1c", alpha=0.85)
    aw.set_xlim(0, max(float(t[-1]), 0.1))
    aw.set_ylim(-1.05, 1.05)
    aw.set_yticks([])
    aw.set_xticks([])
    aw.margins(0)
    asp.specgram(mono, NFFT=2048, Fs=SAMPLE_RATE, noverlap=1024, cmap="magma")
    asp.set_ylim(0, SAMPLE_RATE / 2)
    asp.set_yticks([0, 8000, 16000, 24000])
    asp.set_yticklabels(["0", "8k", "16k", "24k"], fontsize=6)
    asp.set_xlabel("seconds", fontsize=7, color="#6b7280")
    asp.tick_params(axis="both", labelsize=6, colors="#6b7280")
    fig.subplots_adjust(left=0.04, right=0.995, top=0.98, bottom=0.16, hspace=0.06)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ── Report ───────────────────────────────────────────────────────────────────────

CSS = """<style>
.fl { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; color: #0b0b0b; max-width: 1100px; }
.fl h2 { margin: 0 0 4px; }
.fl .meta { color: #6b7280; font-size: 13px; margin-bottom: 14px; line-height: 1.5; }
.fl .brief { background: #f9fafb; border-left: 3px solid #b91c1c; padding: 10px 14px; border-radius: 6px; margin: 12px 0 18px; }
.fl .cap { font-style: italic; color: #374151; font-size: 13.5px; }
.fl details pre { white-space: pre-wrap; font-size: 12px; line-height: 1.45; background: #fff;
  border: 1px solid #e5e7eb; border-radius: 6px; padding: 8px 10px; margin: 6px 0 0; }
.fl summary { cursor: pointer; color: #7f1d1d; font-weight: 600; font-size: 13px; margin-top: 8px; }
.fl .take { border: 1px solid #e5e7eb; border-radius: 12px; padding: 12px 14px; margin: 0 0 18px; background: #fff; }
.fl .take h3 { margin: 0 0 8px; font-size: 15px; }
.fl .take img { width: 100%; border-radius: 6px; display: block; }
.fl audio { width: 100%; margin: 8px 0 4px; }
.fl .chips { display: flex; flex-wrap: wrap; gap: 5px; margin: 6px 0; }
.fl .chip { font-size: 12px; background: #fef2f2; color: #7f1d1d; border: 1px solid #fecaca; border-radius: 999px;
  padding: 1px 9px; font-variant-numeric: tabular-nums; }
.fl .chip.t { background: #f3f4f6; color: #374151; border-color: #e5e7eb; }
.fl .chip.rt { background: #d1fae5; color: #065f46; border-color: #a7f3d0; font-weight: 600; }
.fl .plancap { font-size: 12.5px; color: #4b5563; line-height: 1.5; margin-top: 6px; }
.fl .warn { color: #92400e; background: #fffbeb; font-size: 12px; padding: 6px 9px; border-radius: 6px; margin-top: 6px; }
.fl .err { color: #b91c1c; font-size: 13px; white-space: pre-wrap; }
.fl .note { color: #4b5563; font-size: 12.5px; line-height: 1.5; }
</style>"""


def _chips(items: list[tuple[str, str]]) -> str:
    return '<div class="chips">' + "".join(
        f'<span class="chip {cls}">{html.escape(text)}</span>' for text, cls in items) + "</div>"


def _repro(brief_key: str, seed: int, duration: float | None) -> str:
    cmd = ["flyte", "run", "pipeline.py", "song", "--brief", brief_key, "--seeds", json.dumps([seed])]
    if duration:
        cmd += ["--duration", f"{duration:g}"]
    return " ".join(shlex.quote(c) for c in cmd)


def render_take(take: Take, idx: int, brief_key: str, duration: float | None, heading: str = "") -> str:
    head = f"<h3>{html.escape(heading) if heading else f'Take {idx + 1} · seed {take.seed}'}</h3>"
    if take.error:
        return f'<div class="take">{head}<div class="err">⚠️ {html.escape(take.error)}</div></div>'
    audio, _ = sf.read(take.wav, dtype="float32", always_2d=True)
    uri, note = audio_data_uri(audio)
    player = f'<audio controls preload="metadata" src="{uri}"></audio>' if uri else ""
    warn = f'<div class="warn">{html.escape(note)}</div>' if note else ""
    p, t = take.plan, take.timings

    pin = lambda k: " 📌" if k in take.pinned else ""
    plan_chips = [(f"{v}", "") for v in (
        f"{p['bpm']:g} bpm{pin('bpm')}" if p.get("bpm") else "",
        p.get("keyscale", "") + (pin("keyscale") if p.get("keyscale") else ""),
        f"{p['timesignature']}/4 time{pin('timesignature')}" if str(p.get("timesignature", "")).isdigit() else "",
        f"planned {p['duration']:g}s" if isinstance(p.get("duration"), (int, float)) else "",
        f"language: {p['language']}" if p.get("language") else "",
    ) if v]
    rtf = take.audio_seconds / t["total"] if t.get("total") else 0
    time_chips = [
        (f"{take.audio_seconds:.1f}s of audio", "t"),
        (f"{t.get('total', 0):.0f}s to render" + (f" ({rtf:.2f}x real time)" if rtf else ""), "rt" if rtf >= 1 else "t"),
        (f"first audio at {t['first_audio']:.0f}s", "t") if t.get("first_audio") else ("", ""),
        (f"LM {t['tok_per_s']:.1f} tok/s (real time = {TOKENS_PER_SECOND})", "t") if t.get("tok_per_s") else ("", ""),
        (f"plan {t.get('plan_s', 0):.1f}s", "t"),
        (f"DiT {t.get('dit_s', 0):.1f}s over {t.get('dit_windows', 0)} windows", "t"),
        (f"decoder {t.get('decoder_s', 0):.1f}s", "t"),
    ]
    if t.get("startup", 0) > 10:
        time_chips.append((f"incl. {t['startup']:.0f}s worker startup", "t"))
    time_chips = [c for c in time_chips if c[0]]
    rewritten = p.get("caption", "")
    plan_cap = (f'<div class="plancap"><b>The model\'s own caption</b> (its rewrite of yours, which the '
                f'DiT is conditioned on): {html.escape(rewritten)}</div>') if rewritten else ""
    return (
        f'<div class="take">{head}'
        f'<img src="{waveform_spectrogram_png(audio)}" alt="waveform and spectrogram"/>'
        f'{player}{warn}'
        f'<div class="note"><b>Plan</b> (written by the LM before any music; 📌 = pinned by us, not chosen)</div>{_chips(plan_chips)}'
        f'{plan_cap}'
        f'<div class="note" style="margin-top:8px"><b>Timing</b></div>{_chips(time_chips)}'
        f'<details><summary>reproduce this take</summary><pre>{html.escape(_repro(brief_key, take.seed, duration))}</pre></details>'
        f'</div>'
    )


def render_report(*, title: str, brief_key: str, caption: str, lyrics: str,
                  duration: float | None, takes: list[str], pending: int = 0, meta: str = "") -> str:
    lyr = (f'<details><summary>lyrics, as sent to the model</summary><pre>{html.escape(lyrics)}</pre></details>'
           if lyrics else '<div class="note">🎹 instrumental (no lyrics)</div>')
    length = f"{duration:g}s requested" if duration else "length chosen by the model's plan"
    wait = (f'<div class="note">⏳ {pending} more take{"s" if pending > 1 else ""} rendering; '
            'this page refreshes as each one lands.</div>') if pending else ""
    return (
        f'{CSS}<div class="fl"><h2>{html.escape(title)}</h2>'
        f'<div class="meta">ACE Music V1 Flash on the DGX Spark · {html.escape(length)} · {html.escape(meta)}</div>'
        f'<div class="brief"><div class="cap">🎛️ {html.escape(caption)}</div>{lyr}</div>'
        + "".join(takes) + wait + "</div>"
    )


def render_song_section(*, title: str, caption: str, lyrics: str, take_html: str) -> str:
    """One song of a multi-brief report: its own brief box above its take."""
    lyr = (f'<details><summary>lyrics</summary><pre>{html.escape(lyrics)}</pre></details>'
           if lyrics and any(not ln.startswith("[") for ln in lyrics.splitlines() if ln.strip())
           else '<div class="note">🎹 instrumental (section tags only, no sung lines)</div>')
    return (f'<div class="brief"><div style="font-weight:600;font-size:15px">{html.escape(title)}</div>'
            f'<div class="cap">🎛️ {html.escape(caption)}</div>{lyr}</div>{take_html}')


def render_suite(*, title: str, sections: list[str], pending: list[str], meta: str = "") -> str:
    wait = ""
    if pending:
        wait = ('<div class="note">⏳ still rendering, in order: '
                + html.escape(", ".join(pending)) + '. This page refreshes as each song lands.</div>')
    return (f'{CSS}<div class="fl"><h2>{html.escape(title)}</h2>'
            f'<div class="meta">ACE Music V1 Flash on the DGX Spark · {html.escape(meta)}</div>'
            + "".join(sections) + wait + "</div>")
