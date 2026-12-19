# Commercial generator on Flyte

A whole TV spot from one master prompt, on the DGX Spark devbox:

```
master prompt ──> write_board (Gemma-4) ──> storyboard you can edit
                                              │
          ┌───────────────┬──────────────────┼─────────────────┐
     shot 01..N        voice              music            (all GPU, queued
     LTX-2.5          Qwen3-TTS 1.7B     ACE-Step XL sft    on the one GPU)
          └───────────────┴──────────────────┴──> mix (ffmpeg) ──> final.mp4
```

Every box is its own Flyte task, cached on only its own inputs, so **refining is
cheap**: reprompt or reroll one shot, produce again, and only that shot renders
(~2 min). The other shots, the voice and the music come from cache.

The **Commercial Studio** (a Gradio app, hosted on Flyte or run on the host) drives
all of it: write a storyboard, edit any cell, preview what will re-render, produce,
watch the clips come back, reroll a shot, produce again.

## Run it

Prereqs (one-off, both already done on this devbox):

```bash
# LTX-2.5 weights + its prompt enhancer (the storyboard writer), from the sibling demo
cd ../../video-generation/ltx25-flyte
.venv/bin/flyte run pipeline.py download_weights --with_enhancer
# ACE-Step + Qwen3-TTS into the shared hostPath cache (~15GB, disk-guarded)
cd -; .venv/bin/flyte run pipeline.py stage_models
```

Then:

```bash
.venv/bin/flyte run pipeline.py produce --concept_name kite              # a preset board
.venv/bin/flyte run pipeline.py produce --brief "socks that never lose their pair"
.venv/bin/flyte run pipeline.py write_board --brief "..."                # draft only (JSON)

RUN_MODE=local .venv/bin/python app.py          # the studio on the host, http://<spark>:7866
.venv/bin/flyte deploy pipeline.py orch_env     # register the tasks, then
.venv/bin/python app.py --deploy                # host the studio on Flyte
```

Runs land in the `video-generation` project next to the LTX demo (it has the
HF_TOKEN secret and the staged LTX weights).

## The studio

1. **Master prompt → ✍️ Write storyboard.** The writer drafts brand, style bible,
   every shot (prompt, seconds, voiceover line), the music brief and BPM, the voice
   and how to deliver it. Press again for a different draft.
2. **Edit anything.** Shots are a table: prompt, seconds, VO line, seed. Add or
   delete rows (up to 8).
3. **🧮 Plan** diffs the board against the last one you produced, with the same keys
   the Flyte cache uses: "render shots 3; cached 1, 2, 4, 5, 6; voice cached; music
   new take".
4. **🎬 Produce.** You get the report link right away (clips appear there live);
   when the mix lands, the finished spot, every shot with its VO line, and the music
   bed load into the studio.
5. **Refine.** 🎲 reroll a shot (new seed, same prompt), rewrite its prompt, change
   a VO line, or reprompt the music. There is one music track under the whole spot:
   edit its brief to reprompt it, or 🎲 roll a new take of the same brief.
6. **Open run** reloads any finished run (board + media) to keep refining later.

## Reports

Every task has its own report: each shot plays its clip; **music** and **voice** play
their audio with a waveform + full-band spectrogram (the music-generation demos'
picture, drawn with numpy + PIL since the LTX image has no matplotlib) and a
reproduce command; `produce` shows the whole storyboard live, the timeline with the
VO lines on it, the music bed, and finally the mixed spot. A cache hit has no new
report: open the run that rendered it.

## Results (2026-12-18)

| run | what | result |
|---|---|---|
| `rjwf8bz2fx5glntj9nvp` | Kite, `--concept_name kite` | 23.25s, 4 VO lines each 0.35s into its shot, no spills; loudness rises under every line (voice over ducked music) |
| `rw8n4b6429m5m9z8c9tv` | Glimmer: written by `write_board` from one sentence, produced from the hosted studio | 21.2s, moody and on-brief (keeper at the storm window, the monster's frightened eye); shot 2 came out almost black |
| `rm27wffnvgt82fvzgnsc` | Glimmer refine: shot 2 reprompted in the studio | **143s end to end**: only shot 2 rendered, 4 shots + voice + music were cache hits. The shot now shows a lighthouse beam over the bay, but still no monster: LTX made the lighthouse the subject. Lead with the subject you need to see |

Timings: writer 9s load + 30-70s per draft; music 15s load + 8s for 24s of audio;
voice ~1 min for all lines; a shot ~2 min; the mix seconds.

## What is cached on what

| piece | task | cache key (its inputs) | cost when it misses |
|---|---|---|---|
| shot | `render_shot` | full prompt (with style bible), seconds, seed, size | ~2 min (47s load + ~1 min render) |
| voice | `voice` | all VO lines, speaker, delivery, seed | ~1 min, all lines in one task |
| music | `music` | brief, bpm, whole-second length, seed | ~1-2 min |
| mix | `mix` | not cached | seconds |
| storyboard | `write_board` | not cached (a new draft each press) | ~40-80s |

Titles and shot order are not in any key, so renaming or reordering shots is free.
The music length is rounded to whole seconds so nudging one shot by half a second
does not re-render the music. Each VO line is seeded from its own text, so when one
line changes and the voice task reruns, the unchanged lines come out identical.

## The mix

`audio_core.mix`, one ffmpeg graph:

- **picture**: hard cuts, one timebase (stitched at 24 fps);
- **LTX shot audio** is muted by default in the final spot. Raise the slider under
  **Voice and music** to include generated sound (0.35 restores the previous level).
  Raw clips keep their audio. Changing this level alone reuses cached shots, music and voiceover.
- **voiceover**: each line starts 0.35s into its shot, never on top of the previous
  line (a long line pushes the next one later; the report and studio flag spills);
- **music**: faded in and out, **ducked by a sidechain compressor keyed on the voice**,
  so it dips only while someone talks;
- loudness-normalised to -16 LUFS, AAC 192k.

## The models, and why these

| role | model | why |
|---|---|---|
| video | LTX-2.5 distilled (22B) | the ltx25-flyte demo; 47s load with `disable_mmap`, ~1 min per shot |
| writer | LTX-2.5's **prompt enhancer** (a small Gemma-4) | ships with the LTX weights to write video prompts; no extra model to manage |
| voice | Qwen3-TTS 1.7B CustomVoice | 0% WER in the TTS demo, 9 named speakers, and it takes a delivery instruction |
| music | ACE-Step 1.5 XL **sft** | the music demo's quality pick (turbo smears); empty lyrics = instrumental; runs on the LTX image (diffusers 0.43) |

Two images only: ACE-Step runs on the LTX image, and Qwen3-TTS uses the TTS demo's
`tts-qwen` image (qwen-tts pins its own transformers). Both definitions are copied
verbatim, so their registry tags match and nothing rebuilds.

**Dead end worth knowing:** LTX-2.5's *text encoder* is also a full 48-layer Gemma-4
with a tied LM head and a chat template, so it looks like a free LLM. Generating from
it gives letter soup ("SKNYIFCWPDAEAITGLASF...") at ~6 tokens/s: it is tuned as an
encoder only. The prompt enhancer is the generative one.

## Storage

Every weight stays in the devbox hostPath cache (`/var/lib/kubelet/hf-cache`,
`/mnt/hf` in pods), never in rustfs. `stage_models` checks node disk against the
kubelet's 15% eviction line before it downloads and keeps checking while it does
(same guard as ltx25-flyte). Outputs per spot are small: ~10-20MB of mp4/wav.

## Files

| file | what |
|---|---|
| `board.py` | the storyboard dataclasses, six preset concepts, cache-key plan/diff, writer prompt + parser (no Flyte, no torch) |
| `pipeline.py` | tasks: `stage_models`, `write_board`, `render_shot`, `voice`, `music`, `mix`, `produce` (+ the live report) |
| `audio_core.py` | staging with a disk guard, ACE-Step render, Qwen3-TTS lines, the ffmpeg mix |
| `ltx_core.py` | copied from ltx25-flyte: disk guard, fast loader, LTX generate, report HTML |
| `config.py` | images, envs, hostPath pod template |
| `app.py` | the Commercial Studio (Gradio) |
