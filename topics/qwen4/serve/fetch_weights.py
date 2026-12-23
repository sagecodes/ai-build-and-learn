"""Download a Qwen4 checkpoint once, into the devbox's shared Hugging Face cache.

Every task in the Qwen4 demos mounts that cache, so nothing downloads the 60 GB again.
The vLLM app can't mount it (Knative), so `stage_weights` copies the cached snapshot
into the object store, where the app streams it from. That copy is local, not another
trip to Hugging Face.

    flyte run fetch_weights.py fetch_weights                     # FP8 (default)
    flyte run fetch_weights.py fetch_weights --repo RadixArk/Qwen4-35B-A3B-NVFP4
    flyte run fetch_weights.py stage_weights                     # vllm_server.py runs this
"""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

import flyte
from flyte.io import Dir

from config import CKPT, HF_HUB_CACHE, client_env

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

# A big fetch onto a nearly full disk trips the kubelet's imagefs<15% eviction and takes
# the whole devbox down, control plane included. Refuse early instead.
MIN_FREE_FRACTION_AFTER = 0.18


def _repo_dir(repo: str) -> Path:
    return Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"


def _dir_size(path: Path) -> int:
    # huggingface-hub 2.x keeps blobs in one shared hub/blobs/, so a repo dir may hold only
    # symlinks; older layouts keep blobs/ inside it. Count each resolved file once.
    try:
        seen = {f.resolve() for f in path.rglob("*") if f.is_file()}
        return sum(f.stat().st_size for f in seen)
    except OSError:
        return 0


def _snapshot_worker(repo: str, revision: str, cache_dir: str) -> None:
    """Child process: pin DNS to IPv4 (HF's CDN black-holes IPv6 here), then pull."""
    import os
    import socket

    orig = socket.getaddrinfo
    socket.getaddrinfo = lambda *a, **k: [r for r in orig(*a, **k) if r[0] == socket.AF_INET]
    socket.setdefaulttimeout(120)
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo, revision=revision, cache_dir=cache_dir,
                      token=os.environ.get("HF_TOKEN"))


def _download_with_watchdog(repo: str, revision: str, poll=30, stall_windows=5, min_growth=5_000_000,
                            max_restarts=6) -> None:
    """Pull `repo`, killing and resuming the download whenever throughput flatlines.

    Stalled HF transfers on this box don't error, they just stop. snapshot_download
    resumes from the .incomplete files, so a restart keeps every byte.
    """
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    dest = _repo_dir(repo)
    restarts = 0
    while True:
        p = ctx.Process(target=_snapshot_worker, args=(repo, revision, HF_HUB_CACHE), daemon=True)
        p.start()
        last, stalls = _dir_size(dest), 0
        while p.is_alive():
            time.sleep(poll)
            cur = _dir_size(dest)
            log.info(f"{repo}: {cur / 1e9:.1f} GB (+{(cur - last) / 1e6:.0f} MB/{poll}s)")
            stalls = stalls + 1 if cur - last < min_growth else 0
            last = cur
            if stalls >= stall_windows:
                break
        if p.is_alive():  # stalled
            p.terminate()
            p.join(10)
            if p.is_alive():
                p.kill()
                p.join()
            reason = f"stalled at {last / 1e9:.1f} GB"
        elif p.exitcode == 0:
            log.info(f"{repo}: complete, {_dir_size(dest) / 1e9:.1f} GB")
            return
        else:
            reason = f"worker exited {p.exitcode}"
        restarts += 1
        if restarts > max_restarts:
            raise RuntimeError(f"{repo}: {reason}; gave up after {max_restarts} restarts")
        log.warning(f"{repo}: {reason}; resuming ({restarts}/{max_restarts})")
        time.sleep(5)


@client_env.task(retries=1)
async def fetch_weights(repo: str = CKPT.repo, revision: str = CKPT.revision) -> str:
    """Download `repo` at `revision` into the shared cache and return its snapshot path."""
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    need = sum(s.size or 0 for s in info.siblings)
    have = _dir_size(_repo_dir(repo))
    disk = shutil.disk_usage(HF_HUB_CACHE if Path(HF_HUB_CACHE).exists() else "/")
    after = (disk.free - max(need - have, 0)) / disk.total
    log.info(f"{repo}: {need / 1e9:.1f} GB total, {have / 1e9:.1f} GB already cached; "
             f"disk {disk.free / 1e9:.0f} GB free of {disk.total / 1e9:.0f} GB")
    if after < MIN_FREE_FRACTION_AFTER:
        raise RuntimeError(
            f"Only {after:.0%} of the disk would be free afterwards; the kubelet evicts the "
            f"devbox below 15%. Free space first (docker volume prune -f is the usual win).")

    _download_with_watchdog(repo, revision)
    # The cache can hold several snapshots (an upstream re-upload adds one), so resolve the
    # one for this revision instead of taking whichever directory lists first.
    snap = snapshot_download(repo, revision=revision, cache_dir=HF_HUB_CACHE, local_files_only=True)
    log.info(f"snapshot: {snap}")
    return str(snap)


@client_env.task(cache="auto")
async def stage_weights(repo: str = CKPT.repo, revision: str = CKPT.revision) -> Dir:
    """Upload the cached snapshot of `repo` to the object store for the vLLM app.

    Cached, so redeploying the app reuses the upload. The snapshot's files are symlinks
    into blobs/; hard links give the uploader real files without copying 60 GB.
    """
    import os

    snap = Path(await fetch_weights(repo, revision))  # no-op when already cached
    staged = Path(HF_HUB_CACHE).parent / "staged" / repo.replace("/", "--") / snap.name
    staged.mkdir(parents=True, exist_ok=True)
    for f in snap.rglob("*"):
        if f.is_dir():
            continue
        dst = staged / f.relative_to(snap)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.link(f.resolve(), dst)
    log.info(f"uploading {_dir_size(staged) / 1e9:.1f} GB from {staged}")
    t0 = time.time()
    out = await Dir.from_local(str(staged))
    log.info(f"uploaded in {time.time() - t0:.0f}s: {out.path}")
    return out


if __name__ == "__main__":
    flyte.init_from_config()
    run = flyte.run(fetch_weights)
    print(run.url)
    run.wait()
