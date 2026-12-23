"""LTX-2.5 helpers: storage-safe staging, memory caps, generation, report HTML.

No Flyte imports here, so it is testable on the host. The tasks in pipeline.py are
thin wrappers around these functions.
"""

from __future__ import annotations

import base64
import html
import io
import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

GB = 1e9
GIB = 2**30

# ─────────────────────────────────────────────────────────────────────────────
# Disk: never let a download push the node into eviction
# ─────────────────────────────────────────────────────────────────────────────
#
# The kubelet evicts every pod on the node (control plane, rustfs, all of it) when
# free space on the image filesystem drops under 15%. This has happened on this box
# once already, from a 126GB fetch. The hostPath mount sits on the same filesystem
# (devbox docker volume -> host /), so statvfs on it sees exactly what the kubelet
# sees.

EVICTION_FREE_FRACTION = 0.15
# Headroom we refuse to spend on weights: image builds, other runs, run outputs.
PREFLIGHT_MARGIN_GB = 60.0
# Stop mid-download if free space falls this close to the line (another job could
# be writing at the same time, so preflight alone is not enough).
ABORT_MARGIN_GB = 20.0


def disk_status(path: str) -> dict:
    st = os.statvfs(path)
    total = st.f_blocks * st.f_frsize
    free = st.f_bavail * st.f_frsize
    line = total * EVICTION_FREE_FRACTION
    return {
        "total_gb": total / GB,
        "free_gb": free / GB,
        "evict_line_gb": line / GB,
        "room_gb": (free - line) / GB,  # how much we could write before eviction
    }


class DiskGuardError(RuntimeError):
    pass


def check_disk_preflight(path: str, need_gb: float) -> dict:
    d = disk_status(path)
    after = d["free_gb"] - need_gb
    ok_line = d["evict_line_gb"] + PREFLIGHT_MARGIN_GB
    d["need_gb"] = need_gb
    d["free_after_gb"] = after
    if after < ok_line:
        raise DiskGuardError(
            f"refusing to download {need_gb:.1f}GB: free {d['free_gb']:.0f}GB of "
            f"{d['total_gb']:.0f}GB would drop to {after:.0f}GB, below the kubelet eviction "
            f"line ({d['evict_line_gb']:.0f}GB) + a {PREFLIGHT_MARGIN_GB:.0f}GB margin. "
            f"Free about {ok_line - after:.0f}GB first (docker image prune -a, old rustfs "
            f"blobs; see README 'Disk')."
        )
    return d


# ─────────────────────────────────────────────────────────────────────────────
# Staging: download only what LTX2Pipeline loads
# ─────────────────────────────────────────────────────────────────────────────

METADATA_PATTERNS = ["README.md", "*.json", "*.jinja", "**/*.json", "**/*.jinja", "**/tokenizer*"]

# Components LTX2Pipeline.__init__ takes. Anything else in the repo (transformer_full,
# the distilled LoRA, upsamplers, the diffusion decoder) belongs to other pipelines.
PIPELINE_COMPONENTS = (
    "vae", "audio_vae", "text_encoder", "tokenizer", "connectors", "transformer",
    "vocoder", "processor", "prompt_enhancer", "duration_head", "scheduler",
)

COMPLETE_MARKER = ".ltx25_complete.json"


@dataclass
class StagePlan:
    repo: str
    files: list[str]                    # every file to have on disk
    sizes: dict[str, int]               # repo path -> bytes
    skipped: dict[str, int]             # weight files we deliberately do not fetch
    components: list[str]
    revision: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def total_gb(self) -> float:
        return sum(self.sizes[f] for f in self.files) / GB

    @property
    def skipped_gb(self) -> float:
        return sum(self.skipped.values()) / GB


def _repo_sizes(repo: str, token: str | None) -> tuple[dict[str, int], str]:
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, token=token, files_metadata=True)
    return {s.rfilename: int(s.size or 0) for s in info.siblings}, info.sha


def build_plan(repo: str, meta_dir: Path, token: str | None, *,
               with_enhancer: bool) -> StagePlan:
    """Decide the exact file list from the repo's own index files.

    `meta_dir` already holds every *.json in the repo. For each component folder:
    if it has a `*.safetensors.index.json`, take exactly the shards its weight_map
    names (this is what drops the duplicate shard sets); otherwise take the folder's
    single weight file.
    """
    sizes, revision = _repo_sizes(repo, token)
    index = json.loads((meta_dir / "model_index.json").read_text())
    comps = [k for k, v in index.items()
             if not k.startswith("_") and isinstance(v, list) and v and v[0] is not None
             and k in PIPELINE_COMPONENTS]
    notes = []
    if not with_enhancer and "prompt_enhancer" in comps:
        comps.remove("prompt_enhancer")
        notes.append("prompt_enhancer skipped (opt-in, ~10GB)")

    meta_files = [f for f in sizes if f.endswith((".json", ".jinja")) or "/tokenizer" in f]
    want: set[str] = set(meta_files)
    for c in comps:
        idx = sorted(meta_dir.glob(f"{c}/*.safetensors.index.json"))
        if idx:
            wm = json.loads(idx[0].read_text())["weight_map"]
            for shard in set(wm.values()):
                want.add(f"{c}/{shard}")
        else:
            for f in sizes:
                if f.startswith(f"{c}/") and f.endswith((".safetensors", ".bin")):
                    want.add(f)

    missing = [f for f in want if f not in sizes]
    if missing:
        raise RuntimeError(f"index names files the repo does not have: {missing[:5]}")
    weights = [f for f in sizes if f.endswith((".safetensors", ".bin"))]
    skipped = {f: sizes[f] for f in weights if f not in want}
    return StagePlan(repo=repo, files=sorted(want), sizes=sizes, skipped=skipped,
                     components=comps, revision=revision, notes=notes)


def _local_size(dest: Path, rel: str) -> int:
    p = dest / rel
    return p.stat().st_size if p.is_file() else -1


def missing_files(plan: StagePlan, dest: Path) -> list[str]:
    return [f for f in plan.files if _local_size(dest, f) != plan.sizes[f]]


def _dir_size(path: Path) -> int:
    try:
        return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    except OSError:
        return 0


def _snapshot_worker(repo, local_dir, token, allow_patterns, revision=None) -> None:
    """Child process: pin DNS to IPv4 (HF's CDN black-holes IPv6 here), then pull."""
    import socket as _socket

    _orig = _socket.getaddrinfo
    _socket.getaddrinfo = lambda *a, **k: [r for r in _orig(*a, **k) if r[0] == _socket.AF_INET]
    _socket.setdefaulttimeout(120)
    from huggingface_hub import snapshot_download

    from huggingface_hub.errors import GatedRepoError

    try:
        snapshot_download(repo_id=repo, local_dir=local_dir, token=token, revision=revision,
                          allow_patterns=list(allow_patterns), max_workers=4)
    except GatedRepoError as e:
        print(f"[download] GATED: {e}", flush=True)
        raise SystemExit(GATED_EXIT)


GATED_EXIT = 77  # retrying a 403 is pointless; the parent fails fast on this code


def download_guarded(repo: str, dest: Path, token: str | None, allow: list[str],
                     log=print, poll: int = 30, revision: str | None = None, stall_windows: int = 6,
                     min_growth: int = 5_000_000, max_restarts: int = 6) -> None:
    """snapshot_download in a child process, watched for two things:

    1. a throughput stall (HF's CDN flatlines on this uplink): kill + resume;
    2. node free disk crossing the eviction line + ABORT_MARGIN_GB: kill + raise.
       Something else on the box may be writing too, so the preflight number
       is not a guarantee.
    """
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    restarts = 0
    while True:
        p = ctx.Process(target=_snapshot_worker, args=(repo, str(dest), token, allow, revision),
                        daemon=True)
        p.start()
        last, stalls, stalled = _dir_size(dest), 0, False
        while p.is_alive():
            time.sleep(poll)
            cur = _dir_size(dest)
            d = disk_status(str(dest))
            log(f"[download] {cur / GB:.1f}GB on disk (+{(cur - last) / 1e6:.0f}MB/{poll}s), "
                f"node free {d['free_gb']:.0f}GB, room before eviction {d['room_gb']:.0f}GB")
            if d["room_gb"] < ABORT_MARGIN_GB:
                p.kill()
                p.join()
                raise DiskGuardError(
                    f"aborted: node free space is {d['room_gb']:.0f}GB from the eviction line. "
                    f"Something else is filling the disk; partial files stay in {dest} and the "
                    f"next stage run resumes them.")
            stalls = stalls + 1 if cur - last < min_growth else 0
            last = cur
            if stalls >= stall_windows:
                stalled = True
                break
        if stalled:
            restarts += 1
            log(f"[download] stalled {stall_windows * poll}s; restart {restarts}/{max_restarts}")
            p.kill()
            p.join()
        else:
            p.join()
            if p.exitcode == 0:
                return
            if p.exitcode == GATED_EXIT:
                raise PermissionError(
                    f"{repo} is gated and this HF_TOKEN's account has not been granted access. "
                    f"Accept the license at https://huggingface.co/{repo} with the same account, "
                    f"then re-run.")
            restarts += 1
            log(f"[download] worker exited {p.exitcode}; restart {restarts}/{max_restarts}")
        if restarts > max_restarts:
            raise RuntimeError(f"download failed after {max_restarts} restarts")
        time.sleep(5)


def strip_staging(dest: Path) -> float:
    """Remove orphaned *.incomplete partials left by killed workers. Returns GB freed."""
    staging = dest / ".cache" / "huggingface" / "download"
    if not staging.exists():
        return 0.0
    junk = sum(f.stat().st_size for f in staging.rglob("*.incomplete"))
    for f in staging.rglob("*.incomplete"):
        f.unlink(missing_ok=True)
    return junk / GB


def write_marker(dest: Path, plan: StagePlan) -> None:
    (dest / COMPLETE_MARKER).write_text(json.dumps(
        {"repo": plan.repo, "revision": plan.revision,
         "files": {f: plan.sizes[f] for f in plan.files},
         "staged_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))


@dataclass
class LTXWeights:
    """Where the downloaded weights are. Returned by `download_weights`, passed to
    the GPU tasks, so every run's inputs in the Flyte UI name the exact weights.

    Deliberately a reference, not a flyte.io.Dir: a Dir would copy 72GB into rustfs.
    """
    repo: str
    revision: str        # HF commit sha the files came from
    path: str            # inside a pod (the hostPath mount)
    host_path: str       # inside the flyte-devbox container: `docker exec flyte-devbox ls <this>`
    size_gb: float
    num_files: int
    has_enhancer: bool
    downloaded_at: str
    ready: bool = True   # False for a dry run


def weights_ref(dest: str | Path, host_path: str) -> LTXWeights:
    """Build the reference from the completion marker (raises if not downloaded)."""
    info = verify_staged(dest)
    m = json.loads((Path(dest) / COMPLETE_MARKER).read_text())
    return LTXWeights(repo=m["repo"], revision=m.get("revision", ""), path=str(dest),
                      host_path=host_path, size_gb=round(info["gb"], 2),
                      num_files=info["files"], has_enhancer=info["enhancer"],
                      downloaded_at=m.get("staged_at", ""))


def verify_staged(dest: str | Path) -> dict:
    """GPU-side check: every planned file is on disk at the planned size."""
    dest = Path(dest)
    m = dest / COMPLETE_MARKER
    if not m.exists():
        raise FileNotFoundError(f"{dest} is not staged (no {COMPLETE_MARKER}); run `download_weights` first")
    files = json.loads(m.read_text())["files"]
    bad = [f for f, n in files.items() if _local_size(dest, f) != n]
    if bad:
        raise RuntimeError(f"staged weights are incomplete ({len(bad)} files), e.g. {bad[:3]}; "
                           f"re-run `download_weights`")
    return {"files": len(files), "gb": sum(files.values()) / GB,
            "enhancer": any(f.startswith("prompt_enhancer/") and f.endswith(".safetensors")
                            for f in files)}


# ─────────────────────────────────────────────────────────────────────────────
# Memory: cap against what is actually free, not the pool's total
# ─────────────────────────────────────────────────────────────────────────────

def _meminfo_available() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0.0


def _cgroup_limit() -> float:
    try:
        v = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        return float("inf") if v == "max" else float(v)
    except OSError:
        return float("inf")


def memory_budget(floor_gib: float = 80.0, slack: float = 0.92) -> dict:
    """Bytes this process may use on the GB10's single unified pool.

    `set_per_process_memory_fraction` is a share of TOTAL, but the OS, rustfs and
    other pods spend from the same pool. torch.cuda.mem_get_info is unusable here
    (it raises, or counts page cache as used), so use MemAvailable and the cgroup.
    """
    import torch

    total = torch.cuda.get_device_properties(0).total_memory
    avail = min(_meminfo_available() or total, _cgroup_limit(), total)
    budget = max(avail * slack, floor_gib * GIB)
    budget = min(budget, total * 0.95)
    return {"total_gib": total / GIB, "available_gib": avail / GIB,
            "budget_gib": budget / GIB, "fraction": budget / total}


_CAP: dict | None = None   # set once per process (reusable containers keep it)


def cap_memory(log=print) -> dict:
    """Cap this process once. In a warm (reusable) container the model it already
    holds is missing from MemAvailable, so a second measurement would cap the
    process below what it already uses. Keep the first cap instead."""
    import torch

    global _CAP
    torch.cuda.reset_peak_memory_stats()
    if _CAP is not None:
        log(f"[mem] warm process: keeping the first cap, {_CAP['budget_gib']:.1f}GiB")
        return _CAP
    b = _CAP = memory_budget()
    torch.cuda.set_per_process_memory_fraction(b["fraction"])
    log(f"[mem] pool {b['total_gib']:.1f}GiB, available {b['available_gib']:.1f}GiB, "
        f"capped at {b['budget_gib']:.1f}GiB ({b['fraction']:.0%})")
    return b


def peak_gb() -> float:
    import torch

    return torch.cuda.max_memory_allocated() / GB


# ─────────────────────────────────────────────────────────────────────────────
# Loading + generating
# ─────────────────────────────────────────────────────────────────────────────

# The distilled transformer is trained to run 8 fixed sigmas with every guidance
# path OFF (one transformer call per step). Leaving the pipeline defaults on
# (cfg 3, stg 1, modality 3, audio cfg 7) would triple the cost and fight the
# distillation.
DISTILLED_KW = dict(
    # no num_inference_steps: the sigma list IS the schedule (the card warns a step
    # count would substitute a generic linear schedule and quietly cost quality)
    guidance_scale=1.0, stg_scale=0.0, modality_scale=1.0,
    audio_guidance_scale=1.0, audio_stg_scale=0.0, audio_modality_scale=1.0,
)


# One pipeline per process. On a reusable (Union) container the Python process
# carries over between task calls, so the 22B model loads on the first shot only.
# On plain pods (the OSS devbox) every task is a fresh process and this is a no-op.
_PIPES: dict[tuple[str, bool], object] = {}


def get_pipeline(weights_dir: str, *, with_enhancer: bool, budget_gib: float,
                 log=print) -> tuple[object, bool]:
    """(pipe, warm). Reuses the process's pipeline when the same weights are asked
    for again; a different one replaces it (two 70GB pipelines never fit)."""
    key = (weights_dir, with_enhancer)
    if key in _PIPES:
        log(f"[load] warm container: reusing the loaded pipeline ({weights_dir})")
        return _PIPES[key], True
    if _PIPES:
        import gc

        import torch

        log("[load] dropping the previous pipeline to make room")
        _PIPES.clear()
        gc.collect()
        torch.cuda.empty_cache()
    try:
        pipe = load_pipeline(weights_dir, with_enhancer=with_enhancer, budget_gib=budget_gib, log=log)
    except BaseException:
        # A warm (reusable) process outlives this task: without this, the part that
        # did load stays on the GPU and the next shot's attempt stacks on top of it.
        _free_partial_load(log)
        raise
    _PIPES[key] = pipe
    return pipe, False


def _free_partial_load(log=print) -> None:
    import gc
    import sys

    import torch

    sys.last_traceback = sys.last_value = None   # frames would keep the tensors alive
    gc.collect()
    torch.cuda.empty_cache()
    log(f"[load] failed; freed the partial load, {torch.cuda.memory_allocated() / GB:.1f}GB still allocated")


def load_pipeline(weights_dir: str, *, with_enhancer: bool, budget_gib: float, log=print):
    """LTX2Pipeline straight onto the device.

    device_map="balanced" + explicit max_memory, never `.to("cuda")`: on unified
    memory `.to()` keeps a host copy AND a device copy in the same pool (2x model).
    """
    if not with_enhancer:
        # The fast per-component path (47s vs 378s; see load_pipeline_fast).
        pipe, _ = load_pipeline_fast(weights_dir, log=log)
        return pipe

    import torch
    from diffusers import LTX2Pipeline

    kw = dict(torch_dtype=torch.bfloat16, device_map="balanced", disable_mmap=True,
              max_memory={0: f"{int(budget_gib)}GiB", "cpu": "8GiB"})
    if not with_enhancer:
        kw["prompt_enhancer"] = None
    t = time.time()
    pipe = LTX2Pipeline.from_pretrained(weights_dir, **kw)
    try:
        pipe.vae.enable_tiling()
    except Exception:
        pass
    log(f"[load] LTX2Pipeline in {time.time() - t:.0f}s, "
        f"duration_head={'yes' if getattr(pipe, 'duration_head', None) is not None else 'no'}, "
        f"enhancer={'yes' if getattr(pipe, 'prompt_enhancer', None) is not None else 'no'}, "
        f"allocated {peak_gb():.1f}GB")
    return pipe


def load_pipeline_fast(weights_dir: str, *, log=print) -> tuple[object, dict]:
    """Build LTX2Pipeline component by component, each loaded straight onto cuda.

    Same result as load_pipeline(with_enhancer=False), ~10x faster to load.

    Measured in a GPU pod (diag 2026-12-18, one 9.9GB shard): disk reads 2GB/s, but the
    default mmap path (lazy CPU tensors, then a per-tensor copy to cuda) crawls at
    ~190MB/s because every copy page-faults the file in. Reading each file whole
    (`disable_mmap=True`) and then copying runs at disk speed. That alone was the whole
    6-minute load. Cost: one file's bytes sit in RAM transiently, so the 24GB text
    encoder (all shards merged by transformers) loads FIRST, while the pool is empty.
    Returns (pipe, {component: seconds}).
    """
    import torch
    from diffusers import (AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video,
                           FlowMatchEulerDiscreteScheduler, LTX2Pipeline,
                           LTX2VideoTransformer3DModel)
    from diffusers.pipelines.ltx2.connectors import LTX2TextConnectors
    from diffusers.pipelines.ltx2.duration_head import LTX2DurationHead
    from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE
    from transformers import AutoTokenizer, Gemma4UnifiedForConditionalGeneration

    d, bf = weights_dir, torch.bfloat16
    times: dict[str, float] = {}

    def timed(name, fn):
        t = time.time()
        obj = fn()
        times[name] = time.time() - t
        log(f"[load] {name}: {times[name]:.0f}s")
        return obj

    dm = {"device_map": "cuda", "disable_mmap": True}
    parts = dict(
        text_encoder=timed("text_encoder", lambda: Gemma4UnifiedForConditionalGeneration.from_pretrained(
            d, subfolder="text_encoder", dtype=bf, **dm)),
        transformer=timed("transformer", lambda: LTX2VideoTransformer3DModel.from_pretrained(
            d, subfolder="transformer", torch_dtype=bf, **dm)),
        connectors=timed("connectors", lambda: LTX2TextConnectors.from_pretrained(
            d, subfolder="connectors", torch_dtype=bf, **dm)),
        vae=timed("vae", lambda: AutoencoderKLLTX2Video.from_pretrained(
            d, subfolder="vae", torch_dtype=bf, **dm)),
        audio_vae=timed("audio_vae", lambda: AutoencoderKLLTX2Audio.from_pretrained(
            d, subfolder="audio_vae", torch_dtype=bf, **dm)),
        vocoder=timed("vocoder", lambda: LTX2VocoderWithBWE.from_pretrained(
            d, subfolder="vocoder", torch_dtype=bf, **dm)),
        duration_head=timed("duration_head", lambda: LTX2DurationHead.from_pretrained(
            d, subfolder="duration_head", torch_dtype=bf, **dm)),
        tokenizer=AutoTokenizer.from_pretrained(d, subfolder="tokenizer"),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(d, subfolder="scheduler"),
    )
    pipe = LTX2Pipeline(**parts, processor=None, prompt_enhancer=None)
    try:
        pipe.vae.enable_tiling()
    except Exception:
        pass
    times["total"] = sum(times.values())
    log(f"[load] fast path total {times['total']:.0f}s, allocated {peak_gb():.1f}GB")
    return pipe, times


def describe_transformer(weights_dir: str) -> dict:
    cfg = json.loads((Path(weights_dir) / "transformer" / "config.json").read_text())
    return {k: cfg[k] for k in sorted(cfg) if not k.startswith("_")}


class DurationProbe:
    """Record what the duration head predicted (raw seconds + snapped frames)."""

    def __init__(self, pipe):
        self.last: dict = {}
        head = getattr(pipe, "duration_head", None)
        if head is None:
            return
        # Wrap the true original: a warm (reused) pipeline gets a new probe per task,
        # and wrapping the previous wrapper would stack them.
        orig = getattr(head, "_unprobed_predict", None) or head.predict_num_frames
        head._unprobed_predict = orig

        def wrapped(video_tokens=None, audio_tokens=None, **kw):
            import torch

            with torch.no_grad():
                raw = head(video_tokens, audio_tokens)
            raw_s = float(raw.flatten()[0]) if hasattr(raw, "flatten") else float(raw)
            n = orig(video_tokens, audio_tokens, **kw)
            self.last = {"raw_seconds": raw_s, "num_frames": int(n),
                         "seconds": int(n) / kw.get("frame_rate", 24.0),
                         "min_s": kw.get("min_seconds"), "max_s": kw.get("max_seconds")}
            return n

        head.predict_num_frames = wrapped


@dataclass
class Clip:
    name: str
    prompt: str
    seed: int
    width: int
    height: int
    num_frames: int
    fps: float
    gen_seconds: float
    peak_gb: float
    duration: dict = field(default_factory=dict)  # duration-head readout, if auto
    enhanced_prompt: str = ""
    mp4: str = ""                                  # local path of the full-res file
    video_uri: str = ""
    strip_uri: str = ""
    note: str = ""

    def meta(self) -> dict:
        d = asdict(self)
        d.pop("video_uri")
        d.pop("strip_uri")
        return d


def generate(pipe, prompt: str, *, name: str, seed: int, width: int, height: int,
             num_frames: int | None, fps: float = 24.0, min_s: float = 1.0,
             max_s: float = 8.0, enhance: bool = False, out_dir: Path, probe=None,
             log=print) -> tuple[Clip, list, object]:
    """One clip. Returns (Clip, PIL frames, audio tensor or None)."""
    import numpy as np
    import torch
    from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES
    from PIL import Image

    torch.cuda.reset_peak_memory_stats()
    g = torch.Generator(device="cuda").manual_seed(seed)
    kw = dict(prompt=prompt, width=width, height=height, frame_rate=fps,
              sigmas=DISTILLED_SIGMA_VALUES, generator=g, output_type="np",
              return_dict=False, **DISTILLED_KW)
    if num_frames is None:
        kw.update(num_frames=None, min_seconds=min_s, max_seconds=max_s)
    else:
        kw["num_frames"] = num_frames
    enhanced = ""
    if enhance and getattr(pipe, "prompt_enhancer", None) is not None:
        from diffusers.pipelines.ltx2.utils import LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT

        enhanced = pipe.enhance_prompt(prompt=prompt, system_prompt=LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT,
                                       seed=seed)
        if isinstance(enhanced, (list, tuple)):
            enhanced = enhanced[0]
        if enhanced:
            kw["prompt"] = enhanced
            log(f"[{name}] enhanced prompt: {enhanced[:300]}")
    if probe is not None:
        probe.last = {}
    t = time.time()
    video, audio = pipe(**kw)
    torch.cuda.synchronize()
    dt = time.time() - t

    arr = video[0]
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    frames = [Image.fromarray(f) for f in arr]
    a = audio[0].float().cpu() if audio is not None else None
    sr = getattr(getattr(pipe, "vocoder", None), "config", None)
    sr = getattr(sr, "output_sampling_rate", 24000) if sr is not None else 24000

    out_dir.mkdir(parents=True, exist_ok=True)
    mp4 = out_dir / f"{name}.mp4"
    note = write_mp4(arr, fps, mp4, a, sr)
    clip = Clip(name=name, prompt=prompt, seed=seed, width=width, height=height,
                num_frames=len(frames), fps=fps, gen_seconds=dt, peak_gb=peak_gb(),
                duration=dict(probe.last) if probe is not None else {},
                enhanced_prompt=enhanced, mp4=str(mp4), note=note)
    clip.video_uri, n2 = video_data_uri(mp4)
    clip.note = "; ".join(x for x in (note, n2) if x)
    clip.strip_uri = frame_strip_uri(frames)
    log(f"[{name}] {len(frames)} frames ({len(frames) / fps:.1f}s) in {dt:.0f}s, "
        f"peak {clip.peak_gb:.1f}GB")
    return clip, frames, a


# ─────────────────────────────────────────────────────────────────────────────
# Encoding: full-res file for the output Dir, small copy for the report
# ─────────────────────────────────────────────────────────────────────────────

REPORT_MAX_SIDE = 512
MAX_EMBED_BYTES = 6_000_000


def _stereo(audio):
    import torch

    a = audio if isinstance(audio, torch.Tensor) else torch.as_tensor(audio)
    a = a.squeeze()
    if a.ndim == 1:
        return a[:, None].repeat(1, 2)
    if a.shape[0] < a.shape[1]:
        a = a.T
    return a.repeat(1, 2) if a.shape[1] == 1 else a[:, :2]


def write_mp4(frames_u8, fps: float, path: Path, audio=None, sr: int = 24000) -> str:
    """Mux with diffusers' encode_video; a failed audio mux never costs the clip."""
    from diffusers.utils import encode_video

    if audio is not None:
        try:
            encode_video(frames_u8, fps=fps, output_path=str(path), audio=_stereo(audio),
                         audio_sample_rate=sr)
            return ""
        except Exception as e:
            print(f"[mp4] audio mux failed ({type(e).__name__}: {e}); writing silent", flush=True)
            encode_video(frames_u8, fps=fps, output_path=str(path))
            return "audio mux failed, silent clip"
    encode_video(frames_u8, fps=fps, output_path=str(path))
    return ""


def video_data_uri(mp4: Path) -> tuple[str, str]:
    """Report-sized H.264+AAC copy via ffmpeg (keeps the audio track), base64'd."""
    import subprocess

    with tempfile.TemporaryDirectory() as td:
        small = Path(td) / "s.mp4"
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4),
               "-vf", f"scale='if(gt(iw,ih),{REPORT_MAX_SIDE},-2)':'if(gt(iw,ih),-2,{REPORT_MAX_SIDE})'",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(small)]
        try:
            subprocess.run(cmd, check=True, timeout=300)
            raw = small.read_bytes()
        except Exception as e:
            raw = mp4.read_bytes()
            if len(raw) > MAX_EMBED_BYTES:
                return "", f"preview encode failed ({type(e).__name__}); strip only"
    if len(raw) > MAX_EMBED_BYTES:
        return "", f"preview is {len(raw) / 1e6:.1f}MB, over the embed budget; strip only"
    return "data:video/mp4;base64," + base64.b64encode(raw).decode(), ""


def frame_strip_uri(frames, n: int = 8, w: int = 200) -> str:
    from PIL import Image

    if not frames:
        return ""
    n = min(n, len(frames))
    idx = [round(i * (len(frames) - 1) / max(n - 1, 1)) for i in range(n)]
    fw, fh = frames[0].size
    h = int(fh * w / fw)
    strip = Image.new("RGB", (w * n + 3 * (n - 1), h), "#ddd")
    for i, k in enumerate(idx):
        strip.paste(frames[k].convert("RGB").resize((w, h)), (i * (w + 3), 0))
    buf = io.BytesIO()
    strip.save(buf, format="JPEG", quality=80, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ─────────────────────────────────────────────────────────────────────────────
# Report HTML (no <script>, no external assets: Flyte reports drop both)
# ─────────────────────────────────────────────────────────────────────────────

CSS = """
<style>
.lt{font-family:system-ui,-apple-system,sans-serif;color:#1d1d1b;max-width:1180px}
.lt h1{font-size:22px;margin:4px 0 2px}.lt h2{font-size:17px;margin:22px 0 6px}
.lt .sub{color:#666;font-size:13px;margin-bottom:12px}
.lt .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:14px}
.lt .card{border:1px solid #ddd;border-radius:8px;padding:10px;background:#fafaf7}
.lt video{width:100%;border-radius:6px;background:#000}
.lt .strip{width:100%;border-radius:4px;margin-top:6px}
.lt .p{font-size:13px;margin:6px 0}.lt .m{font-size:12px;color:#555}
.lt .tag{display:inline-block;background:#e8eef7;border-radius:10px;padding:1px 8px;
font-size:11px;margin-right:4px}
.lt table{border-collapse:collapse;font-size:13px;margin:6px 0}
.lt td,.lt th{border-bottom:1px solid #e5e5e5;padding:4px 10px;text-align:left}
.lt .bar{height:10px;background:#4a7bd0;border-radius:3px}
.lt .bad{color:#a33}.lt .ok{color:#2a7a3a}
.lt pre{white-space:pre-wrap;font-size:12px;background:#f2f2ee;padding:8px;border-radius:6px}
</style>
"""

esc = html.escape


def page(title: str, sub: str, body: str) -> str:
    return f'{CSS}<div class="lt"><h1>{esc(title)}</h1><div class="sub">{sub}</div>{body}</div>'


def clip_card(c: Clip, extra: str = "") -> str:
    player = (f'<video controls loop playsinline preload="metadata" src="{c.video_uri}"></video>'
              if c.video_uri else "")
    strip = f'<img class="strip" src="{c.strip_uri}">' if c.strip_uri else ""
    dur = ""
    if c.duration:
        d = c.duration
        dur = (f'<span class="tag">duration head: {d["raw_seconds"]:.2f}s raw '
               f'&rarr; {d["num_frames"]} frames</span>')
    enh = (f'<div class="m"><b>enhanced:</b> {esc(c.enhanced_prompt[:400])}</div>'
           if c.enhanced_prompt else "")
    note = f'<div class="m bad">{esc(c.note)}</div>' if c.note else ""
    return (f'<div class="card">{player}{strip}<div class="p">{esc(c.prompt)}</div>{enh}'
            f'<div class="m">{dur}<span class="tag">{c.width}x{c.height}</span>'
            f'<span class="tag">{c.num_frames} fr = {c.num_frames / c.fps:.1f}s</span>'
            f'<span class="tag">{c.gen_seconds:.0f}s to make</span>'
            f'<span class="tag">peak {c.peak_gb:.0f}GB</span>'
            f'<span class="tag">seed {c.seed}</span></div>{extra}{note}</div>')


def pending_card(name: str, prompt: str, state: str = "queued") -> str:
    return (f'<div class="card"><div class="m">{esc(state)}</div>'
            f'<div class="p">{esc(prompt)}</div></div>')
