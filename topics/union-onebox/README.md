# Union onebox on the DGX Spark

Union Self-Hosted Base in one Docker container (`union-onebox`), next to the
existing Flyte devbox (`flyte-devbox`). Docs:
https://www.union.ai/docs/v2/union/deployment/selfhosted-base/try-locally/

This folder has its own uv project, because onebox needs a far newer SDK
(flyte 2.17 + flyteplugins-union 0.27) than the per-demo venvs, which stay on
flyte 2.2.1.

## Only one at a time

Both publish host port **30080**, so only one runs at a time. Use the switch
script, not the bare CLI:

```bash
./switch.sh onebox   # stop devbox, start onebox
./switch.sh devbox   # stop onebox, resume devbox
./switch.sh status
```

The catch: **swapping to onebox destroys the devbox container.**

- `flyte stop devbox` / `flyte stop onebox` only `docker pause`. A paused
  container still holds its host ports, so the other one fails on 30080.
- The devbox runs with `docker run --rm`, so a real `docker stop` deletes it
  along with its anonymous volumes: every Flyte secret (k3s etcd) and the
  staged hf-cache (/var/lib/kubelet). The named volume `flyte-devbox` (run
  history, image registry, rustfs blobs) survives.
- So `./switch.sh onebox` asks you to type `destroy`, and `./switch.sh devbox`
  re-creates the devbox with `flyte start devbox --gpu`. After that,
  re-create the secrets and re-stage model caches.
- Onebox has no such problem: its data lives in a volume.

## Endpoints

| | onebox | devbox |
|---|---|---|
| UI | http://localhost:30080/v2 | http://localhost:30080/v2 |
| SDK config | `~/.flyte/onebox/config.yaml` | `~/.flyte/config.yaml` / project configs |
| kubeconfig | `~/.flyte/onebox/kubeconfig` | `~/.flyte/devbox` / `docker exec flyte-devbox kubectl` |
| org / project / domain | `onebox` / `flytesnacks` / `development` | `flytesnacks` / `development` |
| object store (reports) | S3 on **30566** | rustfs on **30002** |

Apps (the `apps` add-on): `http://<name>.apps.127-0-0-1.nip.io:30080`.

**Reports tab blank? Forward port 30566.** The UI fetches each report from the
object store with a presigned link to `http://s3.127-0-0-1.nip.io:30566`, and that
name resolves to `127.0.0.1` on whatever machine the browser runs on. Opening the
UI through the Spark's Tailscale IP doesn't change this, so in VS Code forward
**30566** (the onebox's version of the devbox's 30002) and reload the tab.

Created with add-ons `logs,metrics,image-builder,apps`. A container keeps the
add-ons it was made with; changing them needs `--recreate` (data stays).

## GPU (the Spark's GB10)

Stock onebox has no GPU: `flyte start onebox` has no `--gpus` flag, and its
image is bare k3s with no NVIDIA runtime. `gpu/` fixes both:

```bash
./gpu/start-gpu.sh     # builds onebox-gpu:local, recreates union-onebox with --gpus all
uv run flyte --config ~/.flyte/onebox/config.yaml run gpu_check.py nvidia_smi
```

Full write-up, including every error hit along the way: [`gpu/README.md`](gpu/README.md).

`gpu/Dockerfile` grafts the Flyte devbox GPU image's pieces onto onebox (same
k3s v1.34.6): nvidia-container-toolkit + its glibc, a containerd template that
makes `nvidia` the default runtime, and the device plugin manifest. Three
things the devbox image gets for free had to be added:

- `/lib/ld-linux-aarch64.so.1`: the toolkit's loader (bare k3s has none).
- `libm.so.6` + `librt.so.1`: NVML needs them (the devbox has them from its
  Postgres glibc). Without them: `failed to initialize NVML: ERROR_LIBRARY_NOT_FOUND`.
- symlinks from `/usr/lib/aarch64-linux-gnu` to the driver libs that
  `--gpus all` injects into `/usr/lib64` (probably unnecessary).

Recreating keeps all data, and the license with it, because both live in
Postgres on the `union-onebox` volume. Don't run `flyte update onebox`: it
switches back to the stock image without a GPU. To upgrade, run
`docker pull ghcr.io/unionai/onebox:latest`, then `./gpu/start-gpu.sh`.

## Gemma 4 chat on onebox

`gemma4-chat/` is a copy of `topics/gemma4/gemma4-dgx-devbox`, adapted to
onebox: images go through the onebox image builder (no `localhost:30000`
registry), the SDK is pinned to the host's 2.17.2 in both images, and the
chat UI finds vLLM through `flyte.app.AppEndpoint`, not the devbox's
service DNS name.

**Weights bypass onebox's S3.** The bundled S3 (`floci`, a Java emulator)
builds each multipart object in one byte array, so anything over 2 GiB
fails with `500 InternalError` (`OutOfMemoryError: Required array length
2147483639 + ... is too large` in `kubectl -n onebox logs deploy/s3`).
`flyte.prefetch.hf_model` can't work for real models. Instead every pod
mounts one shared HF cache (`gemma4-chat/hf_cache.py`):
`~/.cache/onebox-hf` on the host, mounted at `/hf-cache` in the container
(by `gpu/start-gpu.sh`), then hostPath-mounted at `/mnt/hf` in each pod.

```bash
./load-secrets.sh                      # HF_TOKEN from ../qwen4/.env
export FLYTECTL_CONFIG=~/.flyte/onebox/config.yaml
uv run flyte run gemma4-chat/warm_cache.py warm   # 52 GB into the cache, once (~17 min)
cd gemma4-chat
uv run python vllm_server.py
uv run python chat_app.py
```

**vLLM image:** `vllm/vllm-openai:v0.35.0-aarch64`, not the devbox's
`gemma4-cu130`. flyteplugins-vllm 2.10 and later refuse vLLM older than 0.26
(`ImportError: vllm version >=0.26.0 required, but found 0.19.1`). On the
Spark's 580 driver, 0.35 needs `--attention-backend TRITON_ATTN`.

Verified 2026-12-21: about 2.9 s for a 48-token answer, and the UI pod
reaches vLLM in-cluster.

- Chat UI: http://lively-dawn-61325.apps.127-0-0-1.nip.io:30080
- OpenAI API: http://icy-limit-b3a44.apps.127-0-0-1.nip.io:30080/v1 (model `gemma-4-26b-a4b-it`)

Onebox gives each app a random hostname. `app.url` from `flyte.serve` is the
console page; get the real one with
`flyte.remote.App.get(name=...).endpoint`. Both apps scale to zero after 30
idle minutes. A cold start reads the weights from the local cache, so
nothing is downloaded again.

## Secrets don't survive a recreate

Runs, data and the license live in Postgres on the `union-onebox` volume.
**Secrets are k8s Secrets in k3s state, which a recreate drops.**
`gpu/start-gpu.sh` reruns `./load-secrets.sh` at the end. It reads keys
from an env file through a 0600 temp file, so values never reach a command
line. By default it loads `HF_TOKEN` from `../qwen4/.env`; for others, run
`./load-secrets.sh ../qwen4/.env HF_TOKEN TAVILY_API_KEY ...`.

## Smoke test

```bash
uv run flyte --config ~/.flyte/onebox/config.yaml run hello.py main
```

## License

Without a key the install is read-only. To get a key: in the UI open
Settings -> License -> Get a key, sign in to union.ai, and an org admin issues
a key (a 30-day trial without a contract). Paste it back via Add key. Keys
are checked offline.

## Other commands

```bash
uv run flyte update onebox                  # upgrade the image
uv run flyte stop onebox --delete           # remove container, keep data volume
uv run flyte stop onebox --delete --volume  # remove everything
kubectl --kubeconfig ~/.flyte/onebox/kubeconfig -n onebox get pods
```
