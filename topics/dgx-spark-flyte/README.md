# Flyte on a DGX Spark

How every demo in this repo runs: a local Flyte 2 cluster (the **devbox**) on an NVIDIA DGX Spark, driven from a laptop or a phone over Tailscale. This is the rebuild-from-scratch guide, plus the traps that each cost a stream an afternoon.

- [The machine](#the-machine)
- [1. Host setup](#1-host-setup)
- [2. Start the devbox](#2-start-the-devbox)
- [3. Set up a project](#3-set-up-a-project)
- [4. See the UI and reports](#4-see-the-ui-and-reports) (laptop, and [phone](phone/README.md))
- [5. Pause, restart, upgrade](#5-pause-restart-upgrade)
- [6. Share model weights between pods](#6-share-model-weights-between-pods)
- [7. GB10 memory rules](#7-gb10-memory-rules)
- [8. Writing tasks that behave in a pod](#8-writing-tasks-that-behave-in-a-pod)
- [9. Housekeeping](#9-housekeeping)
- [Troubleshooting](#troubleshooting)

## The machine

| | |
|---|---|
| chip | GB10 Grace-Blackwell, `sm_121a`, **arm64** |
| memory | 128 GB **unified**: CPU and GPU share one ~119.7 GiB pool |
| CPU | 20 cores |
| OS | DGX OS (Ubuntu), Docker + NVIDIA container toolkit preinstalled |

Two consequences shape everything below. Images must be built for `linux/arm64`. And "GPU memory" is the same RAM the OS, Docker and the object store live in, so a memory mistake hangs the whole box instead of raising an OOM ([section 7](#7-gb10-memory-rules)).

## 1. Host setup

```bash
# Python tooling: every project gets its own uv venv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Tailscale: how laptops and phones reach the Spark
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up
tailscale ip -4                      # note this: <spark-ip>

# your user in the docker group (the devbox is a docker container)
sudo usermod -aG docker $USER
```

**Use wired ethernet.** On Wi-Fi the Spark showed 40-100% packet loss with a perfect-looking signal, which reads as "Tailscale is laggy". Check with `tailscale ping <peer>`: under 10 ms is healthy, hundreds of ms means the link is bad. `nmcli radio wifi off` stops traffic drifting back.

Optional, before long GPU sessions:

```bash
sudo swapoff -a                  # swap thrash on unified memory is a silent freeze
sudo nvidia-smi -lgc 300,2100    # hard crashes here are power spikes, not OOM
```

## 2. Start the devbox

The devbox is k3s plus the Flyte backend, a container registry and an S3 object store (rustfs), all inside one docker container named `flyte-devbox`.

```bash
uv tool install flyte==2.2.1 --with "connectrpc==0.10.*"   # or any project venv's flyte
flyte start devbox --gpu             # first start pulls cr.flyte.org/flyteorg/flyte-devbox:gpu-latest
```

It publishes these ports on every interface:

| port | what | used by |
|---|---|---|
| 30080 | Flyte UI + API | browser, `flyte` CLI |
| 30000 | image registry | image builds (`localhost:30000/<image>:<hash>`) |
| 30002 | rustfs (S3) | task inputs/outputs, **report pages** |
| 30081, 30001, 30003, 6443 | apps, misc, k8s API | `flyte serve`, `kubectl` |

`kubectl` works from the host once the devbox is up (`kubectl get pods -n flyte`); every task pod runs in namespace `flyte`.

### Secrets

```bash
flyte create secret HF_TOKEN         # paste a Hugging Face token
flyte create secret OPENAI_API_KEY   # only for the projects that call OpenAI
flyte get secret                     # check
```

Secrets live in the cluster's etcd, so they **do not survive a re-create** ([section 5](#5-pause-restart-upgrade)). Keep the values somewhere you can paste from.

## 3. Set up a project

Each topic folder is self-contained:

```bash
cd topics/<topic>
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt

flyte create project --id <project> --name "<Project>"     # once per cluster; or use flytesnacks
flyte create config --endpoint dns:///localhost:30080 --insecure --builder local \
    -p <project> -d development -o .flyte/config.yaml

flyte run pipeline.py <task>         # runs on the devbox; prints the run URL
```

Pins that matter in `requirements.txt`:

- **`flyte==2.2.1` with `connectrpc==0.10.*`.** connectrpc 0.11 breaks every remote run with `'Headers' object is not callable`, surfaced only as "Failed to get signed url for <bundle>.tar.gz".
- **Exact versions in the task image**, not `>=`. The image resolves at build time and your venv resolved whenever you installed it, so with floors the two silently run different torch/transformers versions and a host smoke test proves nothing.

Images build locally (`--builder local`) for `linux/arm64` and push to the devbox registry at `localhost:30000`.

## 4. See the UI and reports

The run URL looks like `http://localhost:30080/v2/domain/development/project/<project>/runs/<run>`.

**From a laptop** (VS Code Remote-SSH or plain SSH), forward **two** ports: 30080 for the UI and **30002 for reports**. Reports are presigned S3 links hardwired to `http://localhost:30002`, and the signature covers the host, so the link only works through a forward that keeps that exact address.

```bash
ssh -N -L 30080:localhost:30080 -L 30002:localhost:30002 <user>@<spark-ip>
```

- **Report is blank** = the 30002 forward is missing.
- **`NoSuchKey`** = something else on the laptop owns `localhost:30002`, usually Docker Desktop running its own devbox. Check with `lsof -nP -iTCP:30002 -sTCP:LISTEN`, quit it, then re-create the forward (VS Code does not retry a forward that failed to bind, and may silently remap it to 30003, which also breaks).

**From a phone,** port forwards are not an option. See **[phone/README.md](phone/README.md)**: a small relay on the Spark that makes the UI and reports work from any device on the tailnet. On a narrow screen the Report tab hides; pinch-zoom out until the tabs appear.

**Runs older than 30 days** vanish from the runs list. That is a UI guard only: add `?from=now-12M&to=now` to the runs URL. The CLI has no limit (`flyte get run -p <project> --limit 1000`).

## 5. Pause, restart, upgrade

| command | what it really does | keeps |
|---|---|---|
| `flyte stop devbox` | `docker pause` (cgroup freeze). Frees **no** memory. | everything |
| `flyte start devbox --gpu` | un-pauses if paused, else creates | everything |
| re-create (below) | new container, fresh anonymous volumes | run history, images, blobs; **not** secrets or staged cache |

The container's data is split across volumes:

| path in container | volume | survives a re-create? |
|---|---|---|
| `/var/lib/flyte/storage` (`db`, `registry`, `rustfs`) | named volume `flyte-devbox` | yes: run history, built images, all outputs and reports |
| `/var/lib/rancher/k3s` | anonymous | no: k3s state, **secrets** |
| `/var/lib/kubelet` | anonymous | no: the **staged model cache** ([section 6](#6-share-model-weights-between-pods)) |

### Upgrading the devbox image

`stop` + `start` never picks up a newer image; the container has to be re-created.

```bash
# 0. nothing running; note your secrets; tag the old image for rollback
docker tag cr.flyte.org/flyteorg/flyte-devbox:gpu-latest flyte-devbox:gpu-backup
docker pull cr.flyte.org/flyteorg/flyte-devbox:gpu-latest

# 1. remember the kubelet volume, then remove the container (volumes stay)
KUBELET=$(docker inspect flyte-devbox --format \
  '{{range .Mounts}}{{if eq .Destination "/var/lib/kubelet"}}{{.Name}}{{end}}{{end}}')
docker rm -f flyte-devbox

# 2. move the model cache into the named volume so it survives (same disk: a rename)
docker run --rm --entrypoint sh -v $KUBELET:/a -v flyte-devbox:/b \
  cr.flyte.org/flyteorg/flyte-devbox:gpu-latest -c 'mv /a/hf-cache /b/hf-cache-stash'

# 3. start fresh, put the cache back, re-add secrets
yes | flyte start devbox --gpu
docker exec flyte-devbox mv /var/lib/flyte/storage/hf-cache-stash /var/lib/kubelet/hf-cache
flyte create secret HF_TOKEN
```

Tested November 2026: flyte 2.2.1 still submits fine to the new image, and the old runs were all still listed. Roll back with `flyte start devbox --gpu --image flyte-devbox:gpu-backup` after another `docker rm -f flyte-devbox`.

## 6. Share model weights between pods

By default every task pod downloads its model again. Stage the Hugging Face cache once inside the devbox and mount it into pods with a `hostPath`:

```bash
docker exec flyte-devbox mkdir -p /var/lib/kubelet/hf-cache/hub
docker cp ~/.cache/huggingface/hub/models--<org>--<model> flyte-devbox:/var/lib/kubelet/hf-cache/hub/
docker exec flyte-devbox chmod -R a+rwX /var/lib/kubelet/hf-cache
```

- **hostPath resolves inside the `flyte-devbox` container, not on the host.** k3s runs in that container. A hostPath of `~/.cache/huggingface` mounts an empty directory and every task quietly re-downloads.
- **Mount it read-write.** huggingface_hub takes `.lock` files even when every blob is present.
- `topics/rlhf-book/config.py` and `topics/cosmos/config.py` show the `flyte.PodTemplate` wiring.

## 7. GB10 memory rules

On a discrete GPU, over-allocating raises `OutOfMemoryError`. On GB10 the GPU allocates from system RAM, the kernel reclaims from everything else, and **the machine locks up**.

1. **Cap every big process** against what is actually free, not the pool total. `torch.cuda.set_per_process_memory_fraction()` is a share of the 119.7 GiB total, and other processes spend from the same pool. Read free memory from `/proc/meminfo` `MemAvailable`; `torch.cuda.mem_get_info()` is unreliable here (it raises, or counts page cache as used).
2. **Don't load twice.** `from_pretrained(...).to("cuda")` builds the model in RAM and then copies it to "VRAM", which is the same RAM: peak is 2x the model. Use `device_map="balanced"` with an explicit `max_memory` and skip `.to()`. A 72 GB model went from OOM to loading in 9 s.
3. **vLLM:** `gpu_memory_utilization=0.75`, not 0.85. At 0.85 the startup check fails whenever page cache is warm.
4. **`free` is not CUDA free.** After heavy disk I/O, CUDA can fail at context creation ("out of memory" or "no supported devices") while `free -g` shows 97 GB available, because page cache isn't reclaimed in time. Use `torch.load(..., mmap=True)` for big checkpoints and check `cuMemGetInfo` before blaming the model.
5. **A bare SIGSEGV (exit 139) with no traceback** on this box usually means memory pressure, not a code bug.
6. Skip `torch.compile` (Triton has no working `sm_121a` codegen) and CPU offload (moves nothing on unified memory).

## 8. Writing tasks that behave in a pod

- **Run at most 3 runs at once; 1 is safe.** Every run's `a0` orchestrator pod holds 8 Gi + 2 CPU while it waits. Seven runs starved their own 96 Gi GPU children forever (`Insufficient memory`, nothing errors). Queue big batches serially.
- **Set thread counts to 1.** Pods see 20 cores but get a 4-core quota, and OpenBLAS/torch start 20 threads per process: training ran 3-20x slower from CPU throttling. Put `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` in the `TaskEnvironment` `env_vars`.
- **Import sibling modules at the top of the entry script.** `flyte run` bundles only modules loaded at submit time; a lazy import inside a task dies with `ModuleNotFoundError` in the pod. When that's impossible, `TaskEnvironment(include=(...))` ships files explicitly.
- **No graphics driver in pods.** The devbox passes only the CUDA half of the NVIDIA driver. Vulkan apps (Isaac Sim) die with `vkCreateInstance failed` plus a misleading flood of CUDA errors; MuJoCo EGL silently falls back to CPU rendering (3 fps instead of 580). Copy the NVIDIA EGL/GL libraries into the image: `topics/v-jepa/nvgfx.sh` (EGL) and `topics/isaac-sim/nvgfx.sh` (full set).
- **Reports: replace, don't append.** `flyte.report.log()` appends, so repainting a live report stacks a copy per update. `topics/rl-mujoco` has the replace pattern.
- **Videos in reports:** base64 mp4 inside a `<video>` tag works with no JS; encode with PyAV.

## 9. Housekeeping

**rustfs leaks memory.** The object store keeps object bytes in heap and never frees them (40 GB seen after one big model fetch), and on GB10 that comes straight out of the GPU's pool. Restart it before big runs; data is safe on its volume:

```bash
kubectl rollout restart deploy/rustfs -n flyte
```

**Disk.** Everything lands on the host's `/`. Below 15% free, k8s evicts the **whole cluster**, control plane included (`flyte` returns 503). Check `df -h /` before any big download. Recovery: free disk, wait ~5 min for `DiskPressure` to clear, then `flyte abort run` the download so its retry doesn't refill the disk. Safe levers:

```bash
docker volume prune -f       # dangling anonymous volumes only (reclaimed 362 GB once)
docker image prune -a -f     # unused host images; cluster images live elsewhere
```

Old model weights and outputs sit in rustfs (`flyte-data` bucket at `localhost:30002`). Delete them through the S3 API, never by deleting the backing files. Reports live at `<2-char-shard>/<project>/<domain>/<run>/<action>/<attempt>/report.html`.

## Troubleshooting

| symptom | cause | fix |
|---|---|---|
| report tab blank (laptop) | no 30002 forward | forward 30002 |
| report says `NoSuchKey` | another process owns laptop `localhost:30002` | quit Docker Desktop, re-create the forward |
| report tab missing (phone) | narrow layout | zoom out; use the [phone relay](phone/README.md) |
| every run: "Failed to get signed url" | connectrpc 0.11 | pin `connectrpc==0.10.*` |
| run fails: "secret cannot be found" | secret missing (fresh cluster) | `flyte create secret <NAME>` |
| runs stuck QUEUED / child Pending | too many concurrent runs | abort the extras, run serially |
| `ModuleNotFoundError` in pod | lazy import not bundled | import at top level |
| `flyte` CLI 503, pods Pending | disk-pressure eviction | free disk, abort the fetch |
| box freezes on model load | over-allocation on unified memory | cap memory, `device_map` load |
| OOM at `cuDevicePrimaryCtxRetain` | page cache, not real usage | `mmap=True`, kill stray GPU processes |
| exit 139, no traceback | memory pressure (often rustfs heap) | restart rustfs, lower the cap |
| training 3-20x slower in pod | CPU throttling | thread env vars = 1 |
| SSH/Tailscale lag | Wi-Fi packet loss | ethernet |
| new devbox image not used | `stop` only pauses | [re-create](#upgrading-the-devbox-image) |
