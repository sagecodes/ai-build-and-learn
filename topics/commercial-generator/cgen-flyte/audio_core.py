"""Music bed, voiceover and the final mix. Flyte-free; the tasks in pipeline.py call in.

    stage_repo      pull one HF repo into the hostPath hub cache, disk-guarded
    render_music    ACE-Step 1.5 XL sft, instrumental (empty lyrics)
    load_voice /    Qwen3-TTS 1.7B CustomVoice: named speaker + a delivery instruction
    speak
    mix             video + LTX ambience + ducked music + voiceover -> one mp4
"""

from __future__ import annotations

import base64
import json
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from ltx_core import ABORT_MARGIN_GB, GB, DiskGuardError, check_disk_preflight, disk_status

# ─────────────────────────────────────────────────────────────────────────────
# Staging: HF hub cache on the hostPath (so repo-id loads work offline)
# ─────────────────────────────────────────────────────────────────────────────


def is_cached(repo: str) -> bool:
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(repo_id=repo, local_files_only=True)
        return True
    except Exception:
        return False


def _hub_worker(repo: str, token: str | None) -> None:
    import socket

    orig = socket.getaddrinfo
    socket.getaddrinfo = lambda *a, **k: [r for r in orig(*a, **k) if r[0] == socket.AF_INET]
    socket.setdefaulttimeout(120)
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo, token=token, max_workers=4)


def _tree_size(path: Path) -> int:
    try:
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    except OSError:
        return 0


def stage_repo(repo: str, hub_dir: Path, token: str | None, log=print, poll: int = 30,
               stall_windows: int = 6, max_restarts: int = 6) -> str:
    """Download into the hub cache in a child process: kill + resume on a stall, abort
    if node disk nears the eviction line. Returns "cached" or "downloaded"."""
    import multiprocessing as mp

    if is_cached(repo):
        log(f"[stage] {repo}: already in the hub cache")
        return "cached"
    blobs = hub_dir / f"models--{repo.replace('/', '--')}"
    ctx = mp.get_context("spawn")
    restarts = 0
    while True:
        p = ctx.Process(target=_hub_worker, args=(repo, token), daemon=True)
        p.start()
        last, stalls = _tree_size(blobs), 0
        while p.is_alive():
            time.sleep(poll)
            cur = _tree_size(blobs)
            d = disk_status(str(hub_dir))
            log(f"[stage] {repo}: {cur / GB:.1f}GB (+{(cur - last) / 1e6:.0f}MB/{poll}s), "
                f"room before eviction {d['room_gb']:.0f}GB")
            if d["room_gb"] < ABORT_MARGIN_GB:
                p.kill()
                p.join()
                raise DiskGuardError(f"aborted {repo}: node disk is near the eviction line")
            stalls = stalls + 1 if cur - last < 5_000_000 else 0
            last = cur
            if stalls >= stall_windows:
                break
        if p.is_alive():
            p.kill()
            p.join()
            restarts += 1
            log(f"[stage] {repo}: stalled; restart {restarts}/{max_restarts}")
        else:
            p.join()
            if p.exitcode == 0:
                return "downloaded"
            restarts += 1
            log(f"[stage] {repo}: worker exited {p.exitcode}; restart {restarts}/{max_restarts}")
        if restarts > max_restarts:
            raise RuntimeError(f"{repo}: download failed after {max_restarts} restarts")
        time.sleep(5)


# ─────────────────────────────────────────────────────────────────────────────
# WAV in/out with the stdlib (no soundfile dependency in the LTX image)
# ─────────────────────────────────────────────────────────────────────────────

def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    """audio: (samples,) or (channels, samples), float in [-1, 1]."""
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 1:
        a = a[None, :]
    pcm = (np.clip(a.T, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(a.shape[0])
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def rms(audio) -> float:
    a = np.asarray(audio, dtype=np.float32)
    return float(np.sqrt((a ** 2).mean())) if a.size else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Music: ACE-Step 1.5 XL sft (the quality checkpoint; turbo smears, see the
# acestep demo's "quality knobs"). Empty lyrics = instrumental.
# ─────────────────────────────────────────────────────────────────────────────

def render_music(repo: str, caption: str, seconds: float, *, bpm: int = 0, seed: int = 7,
                 out: Path, log=print) -> dict:
    import torch
    from diffusers import AceStepPipeline

    torch.cuda.set_per_process_memory_fraction(0.5)    # 11.5GB model; never starve the box
    t = time.time()
    pipe = AceStepPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16,
                                           disable_mmap=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    load_s = time.time() - t
    log(f"[music] loaded in {load_s:.0f}s")

    t = time.time()
    res = pipe(prompt=caption, lyrics="", audio_duration=float(seconds),
               num_inference_steps=50, guidance_scale=7.0, shift=3.0,
               bpm=bpm or None, generator=torch.Generator("cuda").manual_seed(seed))
    audio = res.audios[0].float().cpu().numpy()          # (channels, samples)
    sr = int(getattr(pipe, "sample_rate", 48000))
    render_s = time.time() - t
    peak = np.abs(audio).max() or 1.0
    audio = audio * (0.89 / peak)                         # -1 dBFS; the mix sets the level
    write_wav(out, audio, sr)
    log(f"[music] {audio.shape[-1] / sr:.1f}s at {sr}Hz in {render_s:.0f}s")
    return {"load_s": load_s, "render_s": render_s, "sr": sr,
            "seconds": audio.shape[-1] / sr, "rms": rms(audio)}


# ─────────────────────────────────────────────────────────────────────────────
# Voice: Qwen3-TTS 1.7B CustomVoice
# ─────────────────────────────────────────────────────────────────────────────

def load_voice(repo: str):
    import torch
    from qwen_tts import Qwen3TTSModel

    from huggingface_hub import snapshot_download

    # Hand qwen-tts a LOCAL folder: given a repo id it calls the hub API for the
    # speech_tokenizer files even when everything is cached, which dies under
    # HF_HUB_OFFLINE. A directory skips that path entirely.
    local = snapshot_download(repo_id=repo, local_files_only=True)
    # sdpa: flash-attn has no cu130 arm64 wheel (same as the TTS demo).
    return Qwen3TTSModel.from_pretrained(local, device_map="cuda:0", dtype=torch.bfloat16,
                                         attn_implementation="sdpa")


def speak(model, text: str, *, speaker: str, instruct: str, seed: int) -> tuple[np.ndarray, int]:
    """One line. Seeded from the line itself, so an unchanged line re-renders identically
    even when a neighbouring line changed and the whole voice task had to run again."""
    import hashlib

    import torch

    s = int(hashlib.sha1(f"{seed}|{text}".encode()).hexdigest()[:8], 16)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    wavs, sr = model.generate_custom_voice(text=text, language="English", speaker=speaker,
                                           instruct=instruct or None)
    a = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
    return trim_silence(a, int(sr)), int(sr)


def trim_silence(a: np.ndarray, sr: int, thresh: float = 0.01, pad: float = 0.05) -> np.ndarray:
    """TTS output often carries dead air at both ends; it would push lines late."""
    idx = np.flatnonzero(np.abs(a) > thresh)
    if idx.size == 0:
        return a
    p = int(pad * sr)
    return a[max(idx[0] - p, 0): min(idx[-1] + p, a.size)]


# ─────────────────────────────────────────────────────────────────────────────
# The mix
# ─────────────────────────────────────────────────────────────────────────────

def probe_seconds(path: Path) -> float:
    return float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout.strip())


def stitch(paths: list[Path], dest: Path) -> list[float]:
    """Hard picture cuts, one timebase, 30ms audio fades at every cut. Returns durations."""
    inputs, chains, labels, durs = [], [], "", []
    for i, p in enumerate(paths):
        inputs += ["-i", str(p)]
        d = probe_seconds(p)
        durs.append(d)
        chains.append(f"[{i}:v]setsar=1,fps=24,format=yuv420p[v{i}]")
        chains.append(f"[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                      f"afade=t=in:d=0.03,afade=t=out:st={max(d - 0.03, 0):.3f}:d=0.03[a{i}]")
        labels += f"[v{i}][a{i}]"
    fc = ";".join(chains) + f";{labels}concat=n={len(paths)}:v=1:a=1[v][a]"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inputs, "-filter_complex", fc,
                    "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "medium",
                    "-crf", "18", "-c:a", "pcm_s16le", str(dest)], check=True)
    return durs


def schedule_vo(shot_durs: list[float], vo: dict[int, float], lead_in: float,
                gap: float = 0.15) -> dict[int, float]:
    """Start each line `lead_in` into its shot, but never on top of the previous line."""
    starts, t, prev_end = {}, 0.0, 0.0
    for i, d in enumerate(shot_durs, 1):
        if i in vo:
            s = max(t + lead_in, prev_end + gap)
            starts[i] = s
            prev_end = s + vo[i]
        t += d
    return starts


def mix(stitched: Path, music: Path | None, vo_lines: dict[int, Path], starts: dict[int, float],
        total: float, dest: Path, *, ambience: float, music_level: float) -> None:
    """Ambience (LTX's own sound) + music ducked under the voice + voice, loudness-normalised.

    The duck is a sidechain compressor keyed by the voice bus, so the music dips only
    while someone is talking.
    """
    inputs = ["-i", str(stitched)]
    fc = [f"[0:a]volume={ambience:.3f}[amb]"]
    n = 1
    mus = None
    if music is not None:
        inputs += ["-i", str(music)]
        fc.append(f"[{n}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                  f"atrim=0:{total:.3f},asetpts=N/SR/TB,afade=t=in:d=0.4,"
                  f"afade=t=out:st={max(total - 1.5, 0):.3f}:d=1.5,volume={music_level:.3f}[mus]")
        mus, n = "[mus]", n + 1
    vo_labels = []
    for i in sorted(vo_lines):
        inputs += ["-i", str(vo_lines[i])]
        ms = int(round(starts[i] * 1000))
        fc.append(f"[{n}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                  f"adelay={ms}:all=1[l{i}]")
        vo_labels.append(f"[l{i}]")
        n += 1
    parts = ["[amb]"]
    if vo_labels:
        fc.append("".join(vo_labels) + f"amix=inputs={len(vo_labels)}:normalize=0:duration=longest,"
                  f"apad=whole_dur={total:.3f}[vo]")
        if mus:
            fc.append("[vo]asplit=2[vo1][vokey]")
            fc.append(f"{mus}[vokey]sidechaincompress=threshold=0.02:ratio=10:attack=15:"
                      f"release=450[duck]")
            parts += ["[duck]", "[vo1]"]
        else:
            parts += ["[vo]"]
    elif mus:
        parts.append(mus)
    fc.append("".join(parts) + f"amix=inputs={len(parts)}:normalize=0:duration=first,"
              "loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[aout]")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inputs,
                    "-filter_complex", ";".join(fc), "-map", "0:v", "-map", "[aout]",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{total:.3f}",
                    "-movflags", "+faststart", str(dest)], check=True)


# ─────────────────────────────────────────────────────────────────────────────
# Report helpers
# ─────────────────────────────────────────────────────────────────────────────

def audio_data_uri(path: Path, kbps: int = 128) -> str:
    """Small AAC copy for the report (a 25s 48k stereo wav is ~5MB)."""
    out = path.with_suffix(".report.m4a")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-c:a", "aac",
                    "-b:a", f"{kbps}k", str(out)], check=True)
    return "data:audio/mp4;base64," + base64.b64encode(out.read_bytes()).decode()


def manifest(**kw) -> str:
    return json.dumps(kw, indent=1, default=str)


def wave_spec_uri(audio, sr: int, w: int = 640, h_wave: int = 70, h_spec: int = 130) -> str:
    """Waveform envelope over a spectrogram (0 to Nyquist), as a PNG data URI.

    The same picture the music-generation demos draw with matplotlib, done with numpy +
    PIL because the LTX image has no matplotlib. The full-Nyquist spectrogram is the
    useful part: a hard horizontal edge near the top is a model rendering through a
    lossy bottleneck."""
    import io

    from PIL import Image, ImageDraw

    a = np.asarray(audio, dtype=np.float32)
    mono = a.mean(0) if a.ndim == 2 else a
    if mono.size < 2048:
        mono = np.pad(mono, (0, 2048 - mono.size))
    img = Image.new("RGB", (w, h_wave + h_spec), "white")
    d = ImageDraw.Draw(img)
    # Envelope: per-column peak, mirrored.
    cols = np.array_split(np.abs(mono), w)
    mid = h_wave / 2
    for x, c in enumerate(cols):
        p = float(c.max()) if c.size else 0.0
        d.line([(x, mid - p * (mid - 2)), (x, mid + p * (mid - 2))], fill=(124, 58, 237))
    d.line([(0, 1), (w, 1)], fill=(239, 68, 68))          # the clipping lines
    d.line([(0, h_wave - 2), (w, h_wave - 2)], fill=(239, 68, 68))
    # Spectrogram: Hann STFT, dB, a dark-to-bright ramp.
    n = 1024
    hop = max(n // 4, (mono.size - n) // w or 1)
    frames = np.lib.stride_tricks.sliding_window_view(mono, n)[::hop] * np.hanning(n)
    mag = 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-6)
    mag = np.clip((mag - (mag.max() - 80)) / 80, 0, 1).T[::-1]   # freq rows, top = Nyquist
    ramp = np.array([[0, 0, 4], [59, 15, 112], [140, 41, 129], [222, 73, 104],
                     [254, 159, 109], [252, 253, 191]], dtype=np.float32)
    idx = mag * (len(ramp) - 1)
    lo = np.floor(idx).astype(int).clip(0, len(ramp) - 2)
    rgb = ramp[lo] + (ramp[lo + 1] - ramp[lo]) * (idx - lo)[..., None]
    spec = Image.fromarray(rgb.astype(np.uint8)).resize((w, h_spec))
    img.paste(spec, (0, h_wave))
    d.text((4, h_wave + 2), f"{sr / 2000:.0f}k", fill="white")
    d.text((4, h_wave + h_spec - 12), "0", fill="white")
    d.text((w - 40, h_wave + h_spec - 12), f"{mono.size / sr:.1f}s", fill="white")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    return x.reshape(-1, ch).T, sr


AUDIO_CSS = """
body{font-family:system-ui,sans-serif;margin:18px;color:#111}
.card{border:1px solid #ddd;border-radius:8px;padding:10px;margin:10px 0;max-width:680px}
.m{color:#555;font-size:13px;margin:4px 0}.tag{display:inline-block;background:#f1f1f1;
border-radius:4px;padding:1px 6px;margin:2px 4px 2px 0;font-size:12px}
audio{width:100%;margin:6px 0}img{max-width:100%;border-radius:4px}
pre{background:#f6f6f6;padding:8px;border-radius:4px;white-space:pre-wrap;font-size:12px}
"""


def audio_card(title: str, path: Path, audio, sr: int, tags: list[str], note: str = "") -> str:
    import html as _h

    return (f"<div class='card'><b>{_h.escape(title)}</b>"
            + (f"<div class='m'>{_h.escape(note)}</div>" if note else "")
            + f'<audio controls preload="metadata" src="{audio_data_uri(path)}"></audio>'
            + f'<img src="{wave_spec_uri(audio, sr)}">'
            + "<div class='m'>" + "".join(f"<span class='tag'>{_h.escape(t)}</span>" for t in tags)
            + "</div></div>")
