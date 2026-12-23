# ACE Music V1 Flash on Flyte: whole songs from a description and lyrics

Render songs with [ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
on the DGX Spark and get **one Flyte report with every take playable in the browser**,
plus a waveform and spectrogram, the model's own plan for the song, and a timing
breakdown.

```bash
uv venv -p 3.12 .venv && uv pip install flyte==2.2.1 "connectrpc==0.10.*" kubernetes numpy soundfile
.venv/bin/flyte run pipeline.py song                              # Bill Harding, 2 takes
.venv/bin/flyte run pipeline.py song --brief smoke --seeds '[42]'  # 30s instrumental check
.venv/bin/flyte run pipeline.py song --seeds '[1, 2, 3, 4]'        # more takes
```

Runs land in the `music-generation` project, `development` domain (`.flyte/config.yaml`).

## What Flash is, and how it differs from ACE-Step

Same organisation as ACE-Step, a different design. ACE-Step 1.5 is a flow-matching
DiT that denoises the whole track at once. Flash puts a **language model in charge**:

```
Qwen3.5-2B "looped" LM   writes a PLAN first: bpm, key, metre, length, language and its
(24 layers run as 32)    own rewrite of your caption. Then music tokens, 25 per second
                         of audio. The middle 8 layers run twice per token.
2B DiT                   music tokens -> latents, one 30.72s window at a time
audio decoder            latents -> 48kHz stereo
```

Because the LM decides the plan, **you do not have to give a duration**: it picks a
length that fits the lyrics. The report shows that plan for every take, so you can see
what the model decided before it sang a note. And because the DiT works window by
window, audio streams out while the LM is still writing the rest of the song.

| | |
|---|---|
| weights fetched | 12.8GB (BF16 LM 3.7, DiT 5.5, decoder 0.7, DSpark drafter 2.9) |
| licence | ACE Music v1 Flash Community License (weights), Apache-2.0 (code) |
| runtime | the upstream `acemusic` package, not diffusers: three resident worker processes |
| LM backend | vLLM 0.35 (PyPI aarch64 wheel), patched to use Triton attention (below) |

## Files

| file | what |
|---|---|
| `pipeline.py` | the `song` task: one GPU pod, the workers loaded once, one take per seed, the report repainted as each take lands |
| `flash_core.py` | Flyte-free: `FlashEngine` (one `acemusic.Pipeline` reused across takes), event parsing, report HTML |
| `prompts.py` | briefs; `normalize_lyrics` turns `[Chorus – note]` into the training format `[Chorus - note]` |
| `config.py` | the image, the attention patch, the shared-HF-cache pod template |

## Running it on the Spark: what it took

**1. The vLLM wheel's flash-attn PTX is too new for the driver.** The PyPI `vllm==0.35.0`
aarch64 wheel installs cleanly next to `torch 2.14.0+cu130` and loads the model, then the
first prefill fails:

```
CUDA error: the provided PTX was compiled with an unsupported toolchain.
```

Driver 580.126 (CUDA 13.0) cannot JIT that PTX. vLLM's Triton attention backend avoids
it, but `acemusic` builds its own engine options and has no backend hook on CUDA. The
image adds one with a sed (`ACEMUSIC_ATTENTION_BACKEND`, set to `TRITON_ATTN` in the
env). The build fails if upstream moves the line the patch anchors on, so a GPU pod
never finds out instead. The FlashInfer CuTe-DSL kernels for the gated delta rule
compile for `sm_121a` without help.

**2. The weights live in the devbox's shared HF cache.** The task mounts
`/var/lib/kubelet/hf-cache` (inside the flyte-devbox container) at `/mnt/hf` and
resolves the snapshot there. The first pod downloads the 12.8GB (3.5 minutes); every
later pod resolves it in seconds.

Do not try to pre-stage it with `docker cp ~/.cache/huggingface/hub/models--ACE-Music--...`.
huggingface_hub 2.x keeps blobs in one shared `hub/blobs/`, so the repo folder is
9.9MB of symlinks and the copy silently stages nothing.

**2b. Clear page cache before the first run.** On the GB10, after a big download plus
an image build, `free` showed 84GB of buff/cache. vLLM then died at
`torch.ones(16, 16)` with `CUDA error: out of memory` on a box that was "97GB
available". Allocating and freeing a large anonymous block evicts the cache:
`cuMemGetInfo` went from starved to 76GB free with no other change.

**3. One Pipeline for every take.** The upstream CLI (`python -m acemusic.generate`)
starts and stops the workers for each song. Here the workers start once per task, so
the first take pays vLLM's compile and graph capture and the rest do not. The report
marks the startup share on the take that paid it.

## Measured

Host smoke test, 30s synthwave instrumental, first song after startup (vLLM, no drafter):

| stage | time |
|---|---|
| worker startup (vLLM compile, CUDA graphs, DiT load) | 46s |
| plan (194 tokens) | 6.1s |
| music tokens (750) | 26.3s, **28.5 tok/s** (real time is 25) |
| DiT, 1 window, 16 midpoint steps | 2.6s |
| decoder | 11.5s |

The LM is the bottleneck, and at 28.5 tok/s it only just beats real time, so a 4-minute
song needs about 3.5 minutes of LM. `--drafter true` turns on the DSpark speculative
draft model, which upstream ships for that reason. It has not been measured here yet.

### First real song: "Bill Harding" (an '80s power ballad), on Flyte

Run `r27mx6kl4rs9g9nqqhqc` in `music-generation`. The caption was the user's one line,
with about 2,250 characters of lyrics in ten tagged sections, and no duration given.

| take | plan the LM wrote | song | render | first audio | LM |
|---|---|---|---|---|---|
| seed 42 | 136 bpm, E♭ minor, 4/4, 350s | **5:49** | 435s (62s worker startup) | 129s | 8,729 tokens, 24.0 tok/s |
| seed 7 | 143 bpm, E♭ minor, 4/4, 310s | **5:14** | 325s, warm | **37s** | 7,861 tokens, 25.0 tok/s |

A warm take renders at about real time (0.97x). Most of the time goes to the LM, which
on a long song falls just below the 25 tok/s real-time line. The DiT (17 windows, 160s)
and the decoder run alongside it as the windows stream out.

**The plan does not take "ballad" literally.** Both takes rewrote the caption as
"epic arena rock" and "power metal anthem", at 136 and 143 bpm. That is not ballad
tempo: the words "power" and "guitar solos" won over "ballad". Take 7's caption even
heard the chorus "BIIIIILL" as "baili". That is the case for fixing tempo outside the
text. `validate_options` already accepts `bpm`, `keyscale` and `timesignature`, which
override the plan, so they are the obvious next knobs to expose on `song`.


### The genre tour: `flyte run pipeline.py genres`

Nine briefs, each with original lyrics written for it (`prompts.GENRES`), one take each at
seed 42, one report. Run `r94nbtpn6dbtncgjhvwx`: 22.5 minutes of music in about 24 minutes,
startup included. Every warm song rendered faster than its own length (0.96 to 0.99x).

| song | asked for | the plan chose | language |
|---|---|---|---|
| Bill Harding ballad | 📌 68 bpm, D♭ major | 68, D♭ major, **2/4**, 5:28, opens on piano | |
| Honky-tonk | "shuffling", "crying pedal steel" | **188 bpm** country rock | en |
| Boom-bap | 📌 90 bpm | 90, E♭ minor; caption says "lo-fi hip-hop" | |
| Gospel | "joyful", "ecstatic modulation" | 107, F major, "funk-rock with gospel" | |
| Synth-pop | 1980s | 120, F major | en |
| Sea shanty | a cappella | 143, C# minor, "modern folk-pop" | |
| Punk | 📌 180 bpm | 180, C# minor, "pop-punk" | |
| Cumbia (Spanish) | Spanish lyrics | 100, F major | **es**, detected |
| Jazz trio | tags only, no sung lines | 125, C major, instrumental | |

**Pins always hold, and the caption often drifts.** Every pinned value came back exactly
as given. Wherever we did not pin, the plan kept the genre but pushed it toward its
modern, more energetic neighbour: honky-tonk became 188 bpm country rock, the shanty
became folk-pop, punk became pop-punk. The tempo you would expect for a genre is the
one thing worth pinning on every brief.
