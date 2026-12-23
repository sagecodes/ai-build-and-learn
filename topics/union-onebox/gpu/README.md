# GPU for Union onebox on the DGX Spark

Stock Union onebox runs no GPU work. This folder fixes that on the DGX Spark
(GB10, aarch64), so a Union task or app can ask for `gpu=1` and get the GPU.

```bash
./start-gpu.sh
cd .. && uv run flyte --config ~/.flyte/onebox/config.yaml run gpu_check.py nvidia_smi
```

Verified 2026-12-21 on onebox 2026.12.3: the node reports
`nvidia.com/gpu: 1`, and `gpu_check.py` prints `nvidia-smi` from inside a task pod.

| | version |
|---|---|
| onebox image | `ghcr.io/unionai/onebox:latest` = 2026.12.3 (k3s v1.34.6) |
| devbox image used as donor | `cr.flyte.org/flyteorg/flyte-devbox:gpu-latest` (k3s v1.34.6) |
| flyte / flyteplugins-union | 2.17.2 / 0.27.0 |
| host driver | 580.126.09 |
| host nvidia-container-toolkit | 1.18.2 |
| docker | 28.5.1 |

## Why it doesn't work out of the box

1. **No GPU flag.** `flyte start onebox` runs `docker run --privileged ...`
   with no `--gpus`, so the driver libraries (libcuda, libnvidia-ml) never
   reach the container. The container is privileged, so `/dev/nvidia0`
   shows up, but nothing can use it.
2. **No NVIDIA runtime inside.** The onebox image is bare k3s: no
   `/usr/bin`, no glibc, no nvidia-container-toolkit. k3s only adds an
   `nvidia` containerd runtime when it finds `/usr/bin/nvidia-container-runtime`.
3. **No device plugin.** Kubernetes never hears about `nvidia.com/gpu`, so a
   pod asking for one stays Pending.

The Flyte devbox GPU image (`flyte start devbox --gpu`) already solves all
three on the same k3s version. So the approach is to take its NVIDIA pieces
and graft them onto the onebox image.

## What the fix is

### 1. A derived image (`Dockerfile`, built as `onebox-gpu:local`)

Copied from the devbox GPU image:

| what | where | why |
|---|---|---|
| `nvidia-container-cli`, `nvidia-container-runtime`, `nvidia-ctk` | `/usr/bin/` | the toolkit; k3s auto-registers the `nvidia` runtime when it finds these |
| `/usr/lib/nvidia/` + `/usr/lib/aarch64-linux-gnu/` | same | the toolkit's own glibc 2.36 + libnvidia-container, libseccomp, libcap |
| `/sbin/ldconfig` | same | the toolkit calls it when it injects libraries into pods |
| `containerd/config.toml.tmpl` | `/var/lib/rancher/k3s/agent/etc/containerd/` | makes `nvidia` the **default** runtime, so pods need no `runtimeClassName` |
| `nvidia-device-plugin.yaml` | `/var/lib/rancher/k3s/server/manifests/` | RuntimeClass + device plugin DaemonSet; k3s applies it at boot |

On top of that, three things the devbox image gets by accident that onebox
lacks (each one was a separate failure, see below):

- `/lib/ld-linux-aarch64.so.1`: the dynamic loader.
- `libm.so.6` and `librt.so.1`: needed by NVML.
- symlinks `/usr/lib/aarch64-linux-gnu/{libnvidia-ml,libcuda}.so.1 -> /usr/lib64/...`
  (probably unnecessary, see failure 2).

Plus `ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
LD_LIBRARY_PATH=/usr/lib/nvidia:/usr/lib64`.

### 2. Start it with `--gpus all` (`start-gpu.sh`)

The CLI can't add `--gpus`, so the script runs the container itself. It uses
the exact `docker run` arguments from `flyteplugins/union/cli/onebox.py`
(same name `union-onebox`, labels, `ONEBOX_*` env, ports 30080/30566/36443,
the `union-onebox` data volume, the `~/.flyte/onebox/kube` mount), plus
`--gpus all` and the new image. It then calls `flyte start onebox`, which sees
a running container, waits for it to be ready, and writes
`~/.flyte/onebox/config.yaml` as usual.

## The failures, in order

What each error looked like, so the next person can recognise it.

**Failure 1: every pod stuck in sandbox creation**

```
fork/exec /usr/bin/nvidia-container-runtime: no such file or directory
```

The binary is there. "No such file" refers to its ELF interpreter,
`/lib/ld-linux-aarch64.so.1`. The devbox symlinks it to
`/usr/lib/pg-glibc/` (its embedded Postgres glibc); bare k3s has no `/lib`
loader at all. Because `nvidia` is the default runtime, this breaks **every**
pod, not just GPU ones. Fix: copy the loader to `/lib/`.

**Failure 2: device plugin crash-loops**

```
failed to create the automatic CDI modifier: failed to generate CDI spec for
mode "auto": failed to construct device spec generators:
failed to initialize NVML: ERROR_LIBRARY_NOT_FOUND
```

This one misleads. `--gpus all` had put `libnvidia-ml.so.1` in `/usr/lib64`,
and `nvidia-ctk cdi generate` from a shell in the container found it fine,
even with an empty environment. The runtime's debug log gave the real reason.
To turn the log on, add this to `/etc/nvidia-container-runtime/config.toml` in
the container:

```toml
[nvidia-container-runtime]
debug = "/var/log/nvidia-container-runtime.log"
log-level = "debug"
```

The log said:

```
could not load NVML library: libm.so.6: cannot open shared object file
```

NVML was found, but it links `libm.so.6` and `librt.so.1`, and the toolkit's
glibc bundle doesn't include them. The devbox only works because its Postgres
glibc (`/usr/lib/pg-glibc`) happens to ship them. Fix: copy those two from
`/usr/lib/pg-glibc`. It's the same glibc 2.36 build as the toolkit's (the
`libc.so.6` md5s match), so the versions can't mismatch.

Two guesses came before that, and neither fixed it: adding `/usr/lib64` to
`LD_LIBRARY_PATH`, and symlinking the driver libs into
`/usr/lib/aarch64-linux-gnu`. Both are still in the image (harmless). The
symlinks probably aren't needed, but the build hasn't been tested without them.

**Failure 3: none.** After the libm fix, the device plugin started, the
node advertised `nvidia.com/gpu: 1`, and a `gpu=1` task ran `nvidia-smi`.

## Things to know

- **Data and license survive recreates, secrets don't.** Runs, the bucket
  and the license key live in Postgres and S3 on the named `union-onebox`
  volume (mounted at `/var/lib/rancher/k3s/storage`), and `start-gpu.sh`
  removes only the container; the license was checked after each of five
  recreates. Secrets are k8s Secrets in the k3s state, which is lost, so
  `start-gpu.sh` reruns `../load-secrets.sh` at the end.
- **Big weights can't go through onebox's S3** (2 GiB object limit). The
  script also mounts `~/.cache/onebox-hf` as `/hf-cache` for a shared
  HF cache; see `../gemma4-chat/hf_cache.py`.
- **Don't run `flyte update onebox`.** It recreates the container from the
  stock image, without the GPU. To upgrade: `docker pull ghcr.io/unionai/onebox:latest`
  and rerun `./start-gpu.sh`. Rebuild against a newer devbox image too if
  k3s versions drift apart; the containerd template is version-sensitive.
- **The donor image must be present.** `docker pull cr.flyte.org/flyteorg/flyte-devbox:gpu-latest`
  if it has been pruned.
- **One at a time with the devbox.** Both publish port 30080. See
  `../README.md` and `../switch.sh`, and note that stopping the devbox
  destroys its container (it runs with `--rm`).
- **The memory is shared.** The GB10 has one 119.7 GiB unified pool, used by
  the host, onebox's control plane and your pods, so the usual Spark vLLM
  `--gpu-memory-utilization` caution applies.
