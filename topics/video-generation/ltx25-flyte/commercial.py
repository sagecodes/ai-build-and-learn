"""A whole TV commercial from LTX-2.5: one GPU task per shot, stitched in the main task.

    flyte run commercial.py commercial                       # default concept (ember-oak coffee)
    flyte run commercial.py commercial --concept kite        # running-shoe spot
    flyte run commercial.py commercial --shots_json '[{"title":"open","seconds":4,"prompt":"..."}]' \
        --style "..." --brand "..."

Shape in the Flyte UI:

    commercial (CPU)  ── download_weights (no-op once downloaded) ──> LTXWeights
                      ├─ render_shot "01 open"   (GPU) ─> mp4 + its own report
                      ├─ render_shot "02 ..."    (GPU)
                      └─ ...  then ffmpeg-stitches every shot into one spot; the report
                              plays the finished commercial over the storyboard.

Shots are submitted together; the box has one GPU, so Kubernetes runs them one at a
time and the rest wait Pending (each asks for the whole GPU + 100Gi).

Continuity: every shot prompt gets the same style bible appended and the same seed.
Each shot is an independent text-to-video generation, so faces and props will drift
between shots; that is the honest limit of T2V-per-shot (an I2V chain from the
previous shot's last frame is the next step).

Cost: on plain pods (the OSS devbox) every shot task loads the 22B model again
(separate pods by design, so each shot is its own retryable, cacheable unit). On Union
(onebox, LTX_TARGET=onebox) the GPU environment is a reusable container: the model loads
on the first shot and later shots find it warm. The report shows load vs render time.
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import flyte
import flyte.io
import flyte.report

import ltx_core as core
from config import WEIGHTS_DIR, WEIGHTS_HOST_DIR, gpu_env, orch_env
from ltx_core import LTXWeights
from pipeline import download_weights

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Concepts (fictional brands)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Shot:
    title: str
    seconds: float
    prompt: str


@dataclass
class Concept:
    brand: str
    logline: str
    style: str           # the "style bible", appended to every shot prompt
    shots: list[Shot]


CONCEPTS: dict[str, Concept] = {
    "ember-oak": Concept(
        brand="Ember & Oak Coffee",
        logline="A grey morning turns golden with the first sip.",
        style=("Cinematic TV commercial, shallow depth of field, warm amber and oak-brown "
               "colour grade, soft morning light, 35mm film look, gentle piano score."),
        shots=[
            Shot("open", 4, "Rain streaks down an apartment window at dawn, the city blue and "
                            "grey beyond it, a quiet hum of traffic, a single soft piano note."),
            Shot("grind", 3, "Extreme close-up: dark roasted coffee beans tumble into a "
                             "burr grinder, the crackle and whirr of grinding."),
            Shot("pour", 4, "Close-up: rich espresso streams from a machine into a white "
                            "ceramic cup, steam curling up, a soft hiss."),
            Shot("sip", 5, "A tired woman in a grey sweater at a kitchen table lifts the cup "
                           "and takes a first sip; her eyes open and she smiles as warm sunlight "
                           "breaks through the window behind her."),
            Shot("street", 4, "The same woman steps out of a brownstone into a bright sunny "
                              "street holding a travel cup, birds and city bustle around her, "
                              "she walks toward the camera smiling."),
            Shot("tagline", 5, "Product hero shot: a kraft-paper coffee bag stands on a wooden "
                               "table beside a steaming cup in golden light. A warm male "
                               "narrator voice says: \"Ember and Oak. Wake up to something "
                               "better.\""),
        ],
    ),
    "kite": Concept(
        brand="Kite Running Shoes",
        logline="Every street is a runway when your feet barely touch it.",
        style=("High-energy sports commercial, punchy contrast, teal and orange grade, "
               "dynamic tracking camera, driving electronic drum beat."),
        shots=[
            Shot("lace", 3, "Close-up of hands pulling the laces tight on a bright orange "
                            "running shoe on a concrete step at sunrise, a drum beat kicks in."),
            Shot("launch", 4, "A young woman with short black curly hair in a teal track jacket and orange running shoes bursts off a city stoop and sprints "
                              "down an empty street at sunrise, the camera tracking low beside her feet."),
            Shot("bridge", 4, "Wide shot: a young woman with short black curly hair in a teal track jacket and orange running shoes crosses a long steel bridge over a "
                              "river, morning mist, rhythmic footsteps on the deck."),
            Shot("stairs", 4, "A young woman with short black curly hair in a teal track jacket and orange running shoes takes a long flight of stone stairs two "
                              "at a time, the camera rising with her, breath and footsteps loud."),
            Shot("summit", 4, "At the top of the stairs, a young woman with short black curly hair in a teal track jacket and orange running shoes stops, hands on hips, "
                              "the city skyline glowing behind her, and grins at the camera."),
            Shot("tagline", 4, "Product hero shot: one plain orange running shoe with no logo, "
                               "no stripes and no branding marks, a smooth seamless upper, rotating "
                               "slowly on a dark reflective surface with a rim light. An energetic "
                               "female narrator voice says: \"Kite. Barely touch the ground.\""),
        ],
    ),
    "nimbus": Concept(
        brand="Nimbus Cloud Pillow",
        logline="Sleep like the sky does.",
        style=("Dreamy surreal TV commercial, soft pastel lavender and moonlight blue palette, "
               "slow floating camera, gentle hazy glow, quiet ambient synth pads."),
        shots=[
            Shot("yawn", 4, "A sleepy man with a grey beard in striped blue pajamas yawns and "
                            "switches off a bedside lamp in a cosy bedroom at night."),
            Shot("sink", 4, "The man with a grey beard in striped blue pajamas lays his head on a "
                            "plump white pillow that puffs up like a cloud and slowly swallows him, "
                            "a soft whoosh."),
            Shot("float", 5, "The man with a grey beard in striped blue pajamas floats asleep on a "
                             "fluffy white cloud high above a moonlit city, drifting slowly, "
                             "distant wind chimes."),
            Shot("sheep", 4, "Fluffy white sheep leap one by one over a glowing crescent moon in a "
                             "starry lavender sky, each landing with a soft boing."),
            Shot("morning", 4, "Morning: the man with a grey beard in striped blue pajamas wakes in "
                               "his bed in warm sunlight, stretches, and smiles, birds chirping."),
            Shot("tagline", 4, "Product hero shot: a plump white pillow resting on a small cloud "
                               "against a pastel sky. A soft whispering female voice says: "
                               "\"Nimbus. Sleep like the sky does.\""),
        ],
    ),
    "dragonbreath": Concept(
        brand="Dragonbreath Hot Sauce",
        logline="Handle with oven mitts.",
        style=("Comedic TV commercial, saturated summer colours, handheld documentary camera, "
               "bright backyard daylight, upbeat surf-rock guitar."),
        shots=[
            Shot("bbq", 4, "A sunny backyard barbecue party, friends laughing around a grill, "
                           "burgers sizzling loudly."),
            Shot("bottle", 3, "Extreme close-up: a red glass bottle with a dragon on the label tips "
                              "and one thick drop of glowing red hot sauce falls onto a chicken wing."),
            Shot("bite", 4, "A cheerful bald man with a thick red beard in a Hawaiian shirt bites "
                            "the chicken wing and freezes, his eyes going wide, his face turning red."),
            Shot("fire", 4, "The bald man with a thick red beard in a Hawaiian shirt breathes a huge "
                            "cartoonish burst of fire across the grill, lighting the coals with a "
                            "loud whoosh while his friends jump back."),
            Shot("cheer", 4, "His friends burst out laughing and cheer, raising their drinks, as the "
                             "bald man with a thick red beard in a Hawaiian shirt grins with smoke "
                             "curling from his ears."),
            Shot("tagline", 4, "Product hero shot: the red dragon hot sauce bottle on a wooden picnic "
                               "table, small flames flickering behind it. A deep gravelly male voice "
                               "says: \"Dragonbreath. Handle with oven mitts.\""),
        ],
    ),
    "clank": Concept(
        brand="Clank 3000 Robot Vacuum",
        logline="The future cleans itself!",
        style=("1950s retro television advertisement, Technicolor pastel mint and pink, film "
               "grain and slight flicker, cheerful big-band jingle, enthusiastic mid-century "
               "announcer."),
        shots=[
            Shot("kitchen", 4, "A 1950s housewife with a blonde victory-roll hairdo in a pink polka "
                               "dot dress gasps at a messy kitchen floor covered in cereal."),
            Shot("unbox", 4, "The housewife with a blonde victory-roll hairdo in a pink polka dot "
                             "dress lifts a shiny round chrome robot vacuum with blinking lights out "
                             "of a box, sparkles and a ding."),
            Shot("zoom", 4, "The round chrome robot vacuum zooms across a checkered kitchen floor "
                            "eating the cereal, beeping happily."),
            Shot("cat", 4, "A fluffy orange cat is chased around the kitchen by the round chrome "
                           "robot vacuum, comedic chase, beeps and a yowl."),
            Shot("ride", 4, "The fluffy orange cat now rides on top of the round chrome robot vacuum "
                            "like a king, calmly circling the clean kitchen."),
            Shot("tagline", 4, "The housewife with a blonde victory-roll hairdo in a pink polka dot "
                               "dress smiles at the camera beside the chrome robot vacuum. An excited "
                               "1950s announcer voice says: \"Clank 3000! The future cleans itself!\""),
        ],
    ),
    "orbit": Concept(
        brand="Orbit Kibble",
        logline="Food for the curious cat.",
        style=("Cinematic sci-fi TV commercial, clean white space station interior and deep "
               "starfield, cool blue rim light, slow weightless camera, soaring orchestral score."),
        shots=[
            Shot("station", 4, "Exterior: a sleek white space station orbiting a glowing blue Earth, "
                               "sunlight glinting off its panels."),
            Shot("float", 4, "Inside the space station, a grey tabby cat in a tiny white astronaut "
                             "suit floats weightlessly past a round window showing Earth."),
            Shot("kibble", 4, "Close-up: crunchy brown kibble pieces float out of a silver pouch and "
                              "drift slowly through the air in zero gravity."),
            Shot("snack", 4, "The grey tabby cat in a tiny white astronaut suit swims through the "
                             "air and snaps up a floating kibble piece, crunching happily."),
            Shot("window", 5, "The grey tabby cat in a tiny white astronaut suit curls up purring "
                              "against the round window as Earth slowly turns below."),
            Shot("tagline", 4, "Product hero shot: a silver pouch of cat food floating in front of "
                               "the Earth among the stars. A calm warm female narrator says: "
                               "\"Orbit. Food for the curious cat.\""),
        ],
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# One shot = one GPU task
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ShotOut:
    index: int
    title: str
    prompt: str
    seconds_asked: float
    num_frames: int = 0
    load_seconds: float = 0.0
    warm: bool = False      # served by a warm reusable container (model already loaded)
    render_seconds: float = 0.0
    peak_gb: float = 0.0
    audio_rms: float = 0.0
    error: str = ""
    mp4: flyte.io.File | None = None


def _frames_for(seconds: float, fps: float = 24.0) -> int:
    return int(round(seconds * fps / 8)) * 8 + 1   # the VAE's 8k+1 grid


def _rms(audio) -> float:
    try:
        return float(audio.float().pow(2).mean().sqrt())
    except Exception:
        return 0.0


# Version-pinned, not "auto": editing the stitcher or the report must not re-render
# 45 minutes of shots. Bump when the RENDER changes (prompts are inputs, so a new
# prompt/seed/style is already a cache miss).
SHOT_CACHE = flyte.Cache(behavior="override", version_override="shot-v1")


@gpu_env.task(report=True, retries=1, cache=SHOT_CACHE)
async def render_shot(weights: LTXWeights, index: int, title: str, prompt: str,
                      seconds: float, style: str, seed: int = 7,
                      width: int = 960, height: int = 544) -> ShotOut:
    """Render one shot. Loads the model, makes the clip, reports it, returns the mp4."""
    core.verify_staged(weights.path)
    full = f"{prompt} {style}".strip()
    out = ShotOut(index=index, title=title, prompt=prompt, seconds_asked=seconds)
    await flyte.report.replace.aio(core.page(
        f"Shot {index:02d}: {title}", core.esc(full), "loading the 22B model..."))
    await flyte.report.flush.aio()

    budget = core.cap_memory(log.info)
    t = time.time()
    pipe, out.warm = core.get_pipeline(weights.path, with_enhancer=False,
                                       budget_gib=budget["budget_gib"], log=log.info)
    out.load_seconds = time.time() - t

    work = Path(tempfile.mkdtemp(prefix=f"shot{index:02d}_"))
    clip, _, audio = core.generate(
        pipe, full, name=f"{index:02d}_{title}", seed=seed, width=width, height=height,
        num_frames=_frames_for(seconds), out_dir=work, log=log.info)
    out.num_frames = clip.num_frames
    out.render_seconds = clip.gen_seconds
    out.peak_gb = clip.peak_gb
    out.audio_rms = _rms(audio) if audio is not None else 0.0
    out.mp4 = await flyte.io.File.from_local(clip.mp4)

    await flyte.report.replace.aio(core.page(
        f"Shot {index:02d}: {title}",
        f"model load {out.load_seconds:.0f}s{' (warm container)' if out.warm else ''} · render {out.render_seconds:.0f}s · "
        f"audio rms {out.audio_rms:.3f}",
        f"<div class='grid'>{core.clip_card(clip)}</div>"))
    await flyte.report.flush.aio()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Stitching
# ─────────────────────────────────────────────────────────────────────────────

def stitch(paths: list[Path], dest: Path) -> None:
    """Hard cuts, re-encoded once so every shot shares one timebase and codec.

    A 30ms fade at each end of every shot's audio removes the click a hard audio cut
    leaves; the picture cuts stay hard (that is what commercials do).
    """
    inputs, chains, labels = [], [], ""
    for i, p in enumerate(paths):
        inputs += ["-i", str(p)]
        dur = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
            capture_output=True, text=True, check=True).stdout.strip())
        chains.append(f"[{i}:v]setsar=1,fps=24,format=yuv420p[v{i}]")
        chains.append(f"[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                      f"afade=t=in:d=0.03,afade=t=out:st={max(dur - 0.03, 0):.3f}:d=0.03[a{i}]")
        labels += f"[v{i}][a{i}]"
    fc = ";".join(chains) + f";{labels}concat=n={len(paths)}:v=1:a=1[v][a]"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inputs, "-filter_complex", fc,
                    "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "medium",
                    "-crf", "18", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                    str(dest)], check=True)


def _timeline(shots: list[ShotOut]) -> str:
    total = sum(s.num_frames for s in shots if s.num_frames) or 1
    colours = ["#c98a4b", "#8a5a3b", "#d9b38c", "#6b8f71", "#4a7bd0", "#a35d6a", "#7a6fb0"]
    segs = "".join(
        f'<div title="{core.esc(s.title)}" style="width:{100 * s.num_frames / total:.2f}%;'
        f'background:{colours[i % len(colours)]};color:#fff;font-size:11px;padding:3px 4px;'
        f'overflow:hidden;white-space:nowrap">{s.index:02d} {core.esc(s.title)} '
        f'{s.num_frames / 24:.1f}s</div>'
        for i, s in enumerate(shots) if s.num_frames)
    return f'<div style="display:flex;border-radius:4px;overflow:hidden;margin:6px 0">{segs}</div>'


def _shot_card(s: ShotOut, strip: str, uri: str, state: str = "") -> str:
    if not s.num_frames:
        return (f"<div class='card'><div class='m'><b>{s.index:02d} {core.esc(s.title)}</b> · "
                f"{core.esc(state or s.error or 'queued')}</div><div class='p'>{core.esc(s.prompt)}</div></div>")
    player = f'<video controls loop playsinline preload="metadata" src="{uri}"></video>' if uri else ""
    img = f'<img class="strip" src="{strip}">' if strip else ""
    return (f"<div class='card'>{player}{img}<div class='p'><b>{s.index:02d} {core.esc(s.title)}</b> "
            f"{core.esc(s.prompt)}</div><div class='m'>"
            f"<span class='tag'>{s.num_frames / 24:.1f}s</span>"
            f"<span class='tag'>{'warm ' if s.warm else ''}load {s.load_seconds:.0f}s</span>"
            f"<span class='tag'>render {s.render_seconds:.0f}s</span>"
            f"<span class='tag'>peak {s.peak_gb:.0f}GB</span>"
            f"<span class='tag'>audio rms {s.audio_rms:.3f}</span></div></div>")


def _strip_from_mp4(path: Path) -> str:
    import av

    with av.open(str(path)) as c:
        frames = [f.to_image() for f in c.decode(video=0)]
    return core.frame_strip_uri(frames, n=6, w=160)


# ─────────────────────────────────────────────────────────────────────────────
# The main task
# ─────────────────────────────────────────────────────────────────────────────

@orch_env.task(report=True)
async def commercial(concept: str = "ember-oak", shots_json: str = "", style: str = "",
                     brand: str = "", seed: int = 7) -> flyte.io.File:
    """Storyboard -> one GPU task per shot -> stitched commercial (+ report)."""
    if shots_json:
        shots = [Shot(**s) for s in json.loads(shots_json)]
        c = Concept(brand=brand or "Custom spot", logline="", style=style, shots=shots)
    else:
        if concept not in CONCEPTS:
            raise ValueError(f"unknown concept {concept!r}; pick from {list(CONCEPTS)} or pass --shots_json")
        c = CONCEPTS[concept]
        if style:
            c.style = style

    weights = await download_weights()
    states = {i: ShotOut(index=i, title=s.title, prompt=s.prompt, seconds_asked=s.seconds)
              for i, s in enumerate(c.shots, 1)}
    media: dict[int, tuple[str, str, Path]] = {}

    def page(status: str, hero: str = "") -> str:
        done = [states[i] for i in sorted(states)]
        cards = "".join(_shot_card(s, *(media.get(s.index, ("", ""))[:2]),
                                   state="" if s.index in media else "queued / rendering")
                        for s in done)
        bible = f"<div class='m'><b>style bible</b> (appended to every shot): {core.esc(c.style)}</div>"
        return core.page(f"{c.brand}: TV spot", core.esc(c.logline) + f" · {status}",
                         hero + _timeline([s for s in done if s.num_frames]) + bible
                         + f"<h2>Storyboard</h2><div class='grid'>{cards}</div>")

    await flyte.report.replace.aio(page(f"rendering {len(c.shots)} shots, one GPU task each"))
    await flyte.report.flush.aio()

    jobs = {
        asyncio.ensure_future(
            render_shot.override(short_name=f"shot {i:02d} {s.title}")(
                weights, i, s.title, s.prompt, float(s.seconds), c.style, seed)): i
        for i, s in enumerate(c.shots, 1)
    }
    work = Path(tempfile.mkdtemp(prefix="spot_"))
    t0 = time.time()
    for fut in asyncio.as_completed(list(jobs)):
        try:
            r: ShotOut = await fut
        except Exception as e:  # one failed shot should not lose the others
            log.warning(f"shot failed: {e}")
            continue
        states[r.index] = r
        local = Path(await r.mp4.download(str(work / f"{r.index:02d}.mp4")))
        uri, _ = core.video_data_uri(local)
        media[r.index] = (_strip_from_mp4(local), uri, local)
        await flyte.report.replace.aio(page(f"{len(media)}/{len(c.shots)} shots done"))
        await flyte.report.flush.aio()

    if not media:
        raise RuntimeError("every shot failed")
    order = [media[i][2] for i in sorted(media)]
    final = work / f"{c.brand.lower().replace(' ', '_').replace('&', 'and')}_spot.mp4"
    stitch(order, final)
    uri, note = core.video_data_uri(final)
    total = sum(states[i].num_frames for i in media) / 24
    loads = sum(states[i].load_seconds for i in media)
    renders = sum(states[i].render_seconds for i in media)
    hero = (f"<h2>The spot ({total:.1f}s, {len(media)} shots)</h2>"
            + (f'<video controls playsinline preload="metadata" src="{uri}"></video>' if uri else
               f"<div class='m bad'>{core.esc(note)}</div>")
            + f"<div class='m'>wall clock {(time.time() - t0) / 60:.1f} min · model loads "
              f"{loads / 60:.1f} min total · rendering {renders / 60:.1f} min total · "
              f"weights {weights.repo}@{weights.revision[:10]}</div>")
    missing = [s.title for i, s in states.items() if i not in media]
    status = "done" + (f"; missing shots: {', '.join(missing)}" if missing else "")
    await flyte.report.replace.aio(page(status, hero))
    await flyte.report.flush.aio()
    log.info("storyboard: " + json.dumps(
        [{k: v for k, v in asdict(states[i]).items() if k != "mp4"} for i in sorted(states)],
        default=str))
    return await flyte.io.File.from_local(str(final))


@orch_env.task(report=True)
async def campaign(concepts: list[str] | None = None, seed: int = 7) -> list[flyte.io.File]:
    """Run several commercials one after another; the report collects every finished spot.

    Serial on purpose: spots then finish one at a time (instead of 30 shots interleaving
    and everything landing at the end), and only one spot's shots queue for the GPU.
    """
    names = concepts or ["kite", "nimbus", "dragonbreath", "clank", "orbit"]
    for n in names:
        if n not in CONCEPTS:
            raise ValueError(f"unknown concept {n!r}; pick from {list(CONCEPTS)}")
    work = Path(tempfile.mkdtemp(prefix="campaign_"))
    done: list[tuple[str, str, str]] = []   # (concept, data uri, note)
    outs: list[flyte.io.File] = []

    async def show(status: str) -> None:
        cards = "".join(
            f"<div class='card'>"
            + (f'<video controls playsinline preload="metadata" src="{uri}"></video>' if uri else "")
            + f"<div class='p'><b>{core.esc(CONCEPTS[n].brand)}</b> · {core.esc(CONCEPTS[n].logline)}</div>"
            + (f"<div class='m bad'>{core.esc(note)}</div>" if note else "") + "</div>"
            for n, uri, note in done)
        todo = "".join(f"<div class='card'><div class='p'><b>{core.esc(CONCEPTS[n].brand)}</b></div>"
                       f"<div class='m'>queued / rendering</div></div>"
                       for n in names if n not in {d[0] for d in done})
        await flyte.report.replace.aio(core.page(
            "Commercial campaign", status, f"<div class='grid'>{cards}{todo}</div>"))
        await flyte.report.flush.aio()

    await show(f"0/{len(names)} spots")
    for n in names:
        try:
            f = await commercial.override(short_name=f"spot {n}")(concept=n, seed=seed)
        except Exception as e:
            done.append((n, "", f"failed: {e}"[:300]))
            await show(f"{len(done)}/{len(names)} spots")
            continue
        outs.append(f)
        local = Path(await f.download(str(work / f"{n}.mp4")))
        uri, note = core.video_data_uri(local)
        done.append((n, uri, note))
        await show(f"{len(done)}/{len(names)} spots")
    return outs
