# LTX-2.5 on Flyte (DGX Spark)

LTX-2.5 (Lightricks, open weights Aug 2026) is a 22B diffusion transformer that
makes **video and a synced audio track in one denoise**, with a Gemma-4 text
encoder. This topic runs the distilled checkpoint (8 steps, guidance off) on the
Spark and puts the clips, sound included, straight into the Flyte report.

It is the follow-up to [`../videogen-flyte`](../videogen-flyte), which ran LTX-2.3
in a multi-model compare. This one goes deep on one model and on what is new in 2.5:

| new in 2.5 | what the showcase does with it |
|---|---|
| **duration head**: leave `num_frames` unset and the model picks a length from the caption | `duration` suite: five prompts from "a balloon pops" to "the sun sinks below the horizon", charted predicted seconds vs prompt |
| joint audio+video, new vocoder | `audio` suite: speech, a drum beat, glass shattering, forest ambience; unmute and check sync |
| dedicated prompt enhancer (small Gemma-4) | opt-in: `--with_enhancer` on `download_weights`, `--enhance` on `showcase` |

## Run it

Project `video-generation` (it already has the `HF_TOKEN` secret).

```bash
cd topics/video-generation/ltx25-flyte
uv venv .venv && uv pip install --python .venv/bin/python "flyte==2.2.1" "connectrpc==0.10.*" kubernetes

.venv/bin/flyte run pipeline.py download_weights --dry_run   # plan + disk check, ~10MB
.venv/bin/flyte run pipeline.py download_weights             # ~72GB into the shared cache, once
.venv/bin/flyte run pipeline.py showcase          # both suites, one model load
.venv/bin/flyte run pipeline.py showcase --suite duration
.venv/bin/flyte run pipeline.py one --prompt "a cat knocks a mug off a desk"
.venv/bin/flyte run pipeline.py main              # download_weights (no-op once done) + showcase
```

**The repo is gated.** Accept the license at
https://huggingface.co/Lightricks/LTX-2.5-Diffusers with the account that owns the
project's `HF_TOKEN`, or `download_weights` fails fast with a `PermissionError`.

## TV commercial (`commercial.py`)

A whole spot from a storyboard: **one GPU task per shot**, stitched in the main task.

```bash
.venv/bin/flyte run commercial.py commercial                     # Ember & Oak Coffee (6 shots, ~25s)
.venv/bin/flyte run commercial.py commercial --concept kite      # Kite running shoes
.venv/bin/flyte run commercial.py commercial --brand "Acme" --style "..." \
    --shots_json '[{"title":"open","seconds":4,"prompt":"..."}, ...]'
```

- `commercial` (CPU) calls `download_weights` (a no-op once downloaded) and passes the
  `LTXWeights` to every `render_shot`, so each shot's inputs name the exact weights.
- `render_shot` (GPU) renders one shot with its own report. All shots are submitted at
  once; with one GPU, Kubernetes runs them one at a time (the rest wait Pending).
- Every prompt gets the concept's **style bible** appended plus a shared seed, for a
  consistent look. Faces and props still drift between shots, because each shot is an
  independent text-to-video run.
- The last shot has a **spoken tagline** ("A warm narrator voice says: ..."). LTX does
  speech far better than on-screen text.
- Stitch: hard cuts, one re-encode (libx264 CRF 18 + AAC), 30ms audio fades at each cut
  so the sound doesn't click. The report plays the finished spot above a colour-coded
  timeline and the storyboard (each shot playable, with load/render time and audio level).
- `render_shot` is cached with a **pinned** version (`shot-v1`): fixing the stitcher or
  the report never re-renders shots. Bump it when the render code changes.
- Cost: separate pods means the 22B model loads once per shot: 47s with the fast loader
  (it was 6.3 min, see "Load time"). The report shows load vs render time per shot.
- **One run per spot** (easiest to inspect and refine): `.venv/bin/python launch_spots.py`
  launches kite, nimbus, dragonbreath, clank and orbit as separate `commercial` runs, one
  after another, printing each run's URL. `launch_spots.py kite clank` for a subset.
  To refine a spot, edit its shots in `commercial.py` and re-run that concept: only the
  changed shots re-render, the rest are cache hits.
- `campaign` does the same inside ONE run and shows every finished spot on one page
  (`.venv/bin/flyte run commercial.py campaign`); handy for a gallery, worse for refining.
- Characters drift between shots unless every shot repeats the same description (hair,
  clothes); the newer concepts do that.

### First spot (2026-12-18, run `rfbkgsztlj2gc9hvktch`)

Ember & Oak, 6 shots, **25.25s**, one consistent amber grade across every shot (the style
bible works). Each shot: ~6.3 min model load (368-382s, warm page cache does NOT help:
the 70GB of weights and the 70GB resident model don't both fit in the 119.7GiB pool) +
38-60s render. So ~45 min wall clock, ~85% of it loading. (That was the slow mmap loader;
with `disable_mmap` each shot loads in ~47s, see "Load time".)

What to look for:
- **The style bible beats the story.** Shot 1 asks for "blue and grey" dawn, but the
  appended "warm amber grade" wins, so there is no grey-to-golden arc. Put mood changes
  in the bible per act, not only in the shot prompt.
- **Identity drift:** the woman is dark-haired in "sip" and blonde in "street".
  Independent T2V per shot cannot hold a character; an I2V chain (seed each shot with
  the previous shot's last frame) is the fix to try next.
- Audio per shot (rms): open 0.06, grind 0.21, pour 0.03, sip 0.04, street 0.04,
  tagline 0.22 (the narrated line is the loudest shot).
- Kubernetes picks which Pending shot runs next (tagline rendered first); the stitch
  orders by shot number.

### Five more spots (2026-12-18, one run each via `launch_spots.py`)

~2 min per shot now (52-55s load + ~1 min render), so a 6-shot spot is ~12 min.

| spot | run | length | what worked | what didn't |
|---|---|---|---|---|
| Kite (shoes) | `r2z8445zm6pdlj84czbc` | 23.3s | same runner in every shot (repeated description fixed the drift) | hero shoe had a real brand's swoosh-like logo |
| Kite v2 | `r46hd4cwzmhwlhst9r99` | 23.3s | only the edited tagline shot re-rendered, the other 5 were cache hits; logo gone | |
| Nimbus (pillow) | `rq5b6rfxfq4qnss2gdbr` | 25.3s | every surreal beat (sinking pillow, city float, sheep over the moon); palette holds | grey beard turns dark by morning |
| Dragonbreath (hot sauce) | `rjr944gfww4ff8sksbg9` | 23.3s | consistent bald red-bearded guy, great wide-eyed freeze; loudest audio | the gag: fire bursts from the grill, not his mouth (plausible beat cartoon) |
| Clank (robot vacuum) | `rhkmz2fjxdqg7mzd6llk` | 24.3s | read "1950s television advertisement" literally: shots framed inside a CRT TV set, cat rides the vacuum | chase shot turned 2D cartoon; one shot drops the TV frame |
| Orbit (cat food) | `rcckn47bsdqsvsghxljs` | 25.3s | astronaut tabby consistent and charming | cat floats OUTSIDE the porthole; Earth looks like an energy orb; tagline pouch tiny |

Prompting lessons, all cheap to apply now that refines re-render one shot:
- Repeat the full character description in every shot; it is the difference between Ember & Oak's
  hair-colour swap and Kite's consistent runner.
- Say "no logo, no branding" on product shots, or the model borrows real ones.
- Spatial words are ambiguous ("past a window" put the cat outside); say "inside the cabin, in front of".
- Style words get taken literally ("television advertisement" -> a TV set on screen).
- The model prefers plausible physics to cartoon gags: write the gag as the literal image
  ("flames shoot out of his open mouth").

## Results (first run, 2026-12-18, run `rwljxq2zs8wjzg7qhvbw`)

Distilled, 8 sigmas, 960x544 @24fps, seed 42, revision `6c8059af7e`.
Load: **7.8 min** from the hostPath cache, 70.1GB resident. Peak 72-75GB while generating.

**Duration head: 5/5 in the intended order**, never hitting the 8s cap:

| prompt | head predicted | clip | time to make |
|---|---|---|---|
| balloon pops | 1.95s | 41 fr = 1.7s | 25s |
| door slams | 3.03s | 73 fr = 3.0s | 38s |
| milk pour | 3.55s | 81 fr = 3.4s | 42s |
| walk the street | 4.44s | 105 fr = 4.4s | 54s |
| sunset | 6.88s | 161 fr = 6.7s | 83s |

Generation is roughly 12s of compute per second of 960x544 video (5s clips: 58-61s).

**Audio** (every clip has a 48kHz stereo AAC track; loudness measured from the file):
drums rms 0.26, speech 0.14, slam 0.13, pop 0.11, glass 0.08, sunset 0.03, forest 0.03,
pour 0.004, **walk 0.000 (digitally silent, though the prompt asks for rain pattering)**.
Loudness follows the content, but sound is not guaranteed.

**What it got wrong:** the balloon never pops. The head picked a pop-sized length, debris
flies, and the balloon stays whole the whole clip. Duration and event are separate skills.
What it got right: the sunset sinks across the clip, the glass shatters and the shards
stay on the floor, the anchor talks to camera.

## Disk: why this demo is built the way it is

The Spark's disk runs near full, and when free space drops under **15%** the kubelet
evicts *every* pod on the node, the Flyte control plane and rustfs included. That
has happened here once, from a 126GB model fetch.

Note `df -h` reports TiB. 15% of the 3.7TiB disk is ~610GB **decimal**, so
"650G free" in `df` was only ~49GB of real room. The `download_weights` task measures from
inside the pod (statvfs on the hostPath, same filesystem the kubelet watches) and
prints the honest number.

What the demo does about it:

1. **Weights are never a Flyte Dir.** The old demo returned weights as a Dir, so one
   model occupied the fetch pod's disk, the rustfs blob store, *and* the GPU pod's
   disk. Here `download_weights` writes once into the devbox hostPath cache
   (`/var/lib/kubelet/hf-cache/local/LTX-2.5-Diffusers`, mounted at `/mnt/hf`) and
   every GPU pod reads it in place. Nothing big passes through rustfs, which also
   dodges its heap leak on big transfers.
2. **Only what `LTX2Pipeline` loads.** The repo is 174GB: the transformer is shipped
   as both a 4-shard and an 8-shard set, plus `transformer_full` (dev), a distilled
   LoRA, a single-file copy of the connectors, upsamplers and a diffusion decoder.
   `build_plan` reads each component's `*.index.json` and fetches only the shards
   the weight map names. Its report lists exactly what was skipped.
3. **Guarded download.** Preflight refuses if the download would leave less than
   eviction line + 60GB. While downloading it re-checks every 30s and kills the
   pull at eviction line + 20GB (something else could be writing at the same time).
   Partials stay on disk; the next `download_weights` run resumes them.
4. **First image build costs ~50GB of disk** (buildkit cache, the registry push and
   the node's containerd pull each hold a copy of the torch+diffusers image). Measured
   2026-12-18: free space fell 650G to 601G across the first build.
5. **Small outputs.** Run outputs are the mp4s (a few MB each) plus `clips.json`.

Disk reclaimed for this topic (2026-12-18), all old weight Dirs in rustfs: every July
`videogen-flyte` model (LTX-2.3, wan22-i2v-a14b, skyreels-14b, wan21-vace-14b, ...),
the July image-gen models (flux2-dev, chroma x3, krea-2-turbo, flux1-schnell x3,
zimage-turbo x4) and five duplicate gemma-4-26B prefetches (the one the gemma4 demo uses,
`r2vggtznhpgfsqbsqxxz`, was kept, as was all Qwen4 data). Rerunning one of those demos
re-downloads; bump its cache version, because Flyte's cache still points at the deleted blobs.

**rustfs deletes don't free disk by themselves**: objects move to
`/data/.rustfs.sys/tmp/.trash` and stay until `kubectl rollout restart deploy/rustfs -n flyte`
(only with no task moving data).

The weight download itself: 70.1GB in 14 min (~83MB/s) with Xet.

## Downloads

`download_weights` uses the project's `HF_TOKEN` secret (required for the gated repo,
and authenticated requests get better rate limits) and huggingface_hub 2.x's **Xet**
backend with `HF_XET_HIGH_PERFORMANCE=1`. It returns an `LTXWeights` reference
(repo, HF commit sha, pod path, host path, size). `showcase` and `one` take it as an
input, so each run's inputs record exactly which weights it used. To look at the
files from the host: `docker exec flyte-devbox ls /var/lib/kubelet/hf-cache/local/LTX-2.5-Diffusers`.

## Load time: mmap was the whole problem

The first runs spent ~6.3 min loading the model and under a minute rendering. A diagnostic
in a GPU pod (one 9.9GB shard) found why:

| path | 9.9GB |
|---|---|
| `cat` the file | 4.9s (disk is fine, 2GB/s) |
| default: mmap'd CPU tensors, then per-tensor `.to("cuda")` | **52.8s** (~190MB/s) |
| `safetensors.load_file(device="cuda")` | 4.9s |

Every tensor copy page-faults the mmap'd file in. `disable_mmap=True` on each component's
`from_pretrained` (diffusers and transformers both take it) reads files whole instead:
**full load 378s -> 47s** (text encoder 129->16s, transformer 192->26s), identical output.
`ltx_core.load_pipeline_fast` loads component by component, text encoder first (transformers
holds all of its shards in RAM at once, so it goes while the pool is empty).
`pipeline.py bench_load` re-measures it.

## Next: reusable containers (Union) would remove the per-shot load

`commercial.py` gives every shot its own pod, so every shot reloads the 22B model. On the
OSS devbox that is the price of per-shot tasks (own report, own cache entry, own retry):

| per shot | load | render |
|---|---|---|
| first version (mmap loader) | 6.3 min | ~1 min |
| now, devbox (`disable_mmap` loader) | ~47-52s | ~1 min |
| Union reusable container | ~0 after the first shot | ~1 min |

The Flyte 2 SDK already has the hook: a `TaskEnvironment(..., reusable=flyte.ReusePolicy(
replicas=1, concurrency=1))` keeps a warm container whose Python process carries over
between task invocations. With a module-level pipeline cache in `render_shot` (load on
first call, reuse after), the model loads once per campaign while each shot stays its own
task in the UI. Reusable containers need Union's backend; the OSS devbox doesn't run them,
which is why this demo stays on plain pods for now.

Two other ways to get "load once" on the devbox, with their trade-offs:
- **Model as an endpoint** (a Flyte app holding `LTX2Pipeline`, like the Gemma / Qwen4
  vLLM servers): shots become HTTP calls from CPU tasks. Holds the box's only GPU while
  it is up, needs one request at a time, startup must beat Knative's ~12 min deadline
  (easy at 47s). Planned for the commercial-generator topic, where a Gradio app drives it.
- **One task per spot** rendering every shot in-process: fastest on the devbox, but the
  storyboard is no longer one task per shot.

## Memory

~72GB of bf16 weights (transformer 38GB, Gemma-4 12B text encoder 24GB,
connectors 6GB, VAEs + vocoder 2GB) on the 119.7GiB unified pool.

- Loaded with `device_map="balanced"` + explicit `max_memory`, never `.to("cuda")`:
  on unified memory `.to()` holds a host copy and a device copy in the same pool.
- `set_per_process_memory_fraction` is set from `MemAvailable` and the pod cgroup,
  not the pool total (`torch.cuda.mem_get_info` is unusable on GB10).
- If a big run OOMs or dies with a bare SIGSEGV, check rustfs's heap first:
  `kubectl rollout restart deploy/rustfs -n flyte` (only while no task is moving data).

## Files

| file | what |
|---|---|
| `config.py` | image (exact pins), hostPath pod template, stage/gpu/orch environments |
| `ltx_core.py` | disk guard, staging plan, memory cap, load/generate, mp4 + report HTML |
| `pipeline.py` | tasks: `download_weights`, `showcase`, `one`, `main` |
| `prompts.py` | the `duration` and `audio` suites |
| `commercial.py` | TV spot: concepts, `render_shot` (one GPU task per shot), `commercial` (stitch + report), `campaign` |
| `launch_spots.py` | host script: each concept as its own run, sequentially |

## Settings

Distilled = 8 fixed sigmas (`DISTILLED_SIGMA_VALUES`) with **every** guidance path
off (`guidance_scale`, `modality_scale`, `audio_guidance_scale` = 1, `stg_scale` = 0).
The pipeline defaults (cfg 3, STG 1, modality 3, audio cfg 7) are for the dev model;
on the distilled one they triple the cost and fight the distillation.
Default 960x544 (the model card's) at 24fps; the duration suite is clamped to [1s, 8s].
