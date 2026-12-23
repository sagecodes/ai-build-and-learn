"""Commercial Studio: a Gradio app that drives the `produce` workflow on Flyte.

It is a launcher, not a GPU box: every button submits (or reads) a Flyte run.

    Master prompt -> "Write storyboard" (Gemma-4 drafts every shot, line, music brief)
    -> edit anything (shots, voiceover lines, music brief, voice) -> Produce
    -> watch the run's report -> the finished spot, every shot, the music and the
    voice come back into the studio -> reroll or reprompt any shot -> Produce again.

Only what changed re-renders. "Plan" shows that before you press Produce: it diffs
the board against the last one produced, using the same keys as the Flyte cache.

Two ways to run it:

  1. Host (fast loop, no deploy): the UI runs on the devbox host and submits runs.
       RUN_MODE=local .venv/bin/python app.py
  2. Hosted on Flyte (a 1-CPU app pod):
       .venv/bin/flyte deploy pipeline.py orch_env      # registers produce + its tasks
       .venv/bin/python app.py --deploy

Env: FLYTE_UI_URL (default http://localhost:30080) for the report links,
     CGEN_RUNS (default ./runs) where finished spots are downloaded.
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from urllib.parse import urlparse

import flyte
import flyte.app

from board import CONCEPTS, Board, Shot, concept, plan, vo_seconds
from config import APP_NAME, APP_PORT, DOMAIN, PROJECT, VOICES, app_image

_here = Path(__file__).parent
FLYTE_UI_URL = os.environ.get("FLYTE_UI_URL", "http://localhost:30080")
RUN_MODE = os.environ.get("RUN_MODE", "remote")
# Gradio only serves files from allowed folders; launch() passes this one.
RUNS_DIR = Path(os.environ.get("CGEN_RUNS") or (
    str(_here / "runs") if RUN_MODE == "local" else "/tmp/cgen-runs"))
MAX_SHOTS = 8
COLS = ["title", "seconds", "video prompt", "voiceover line", "seed"]

env = flyte.app.AppEnvironment(
    name=APP_NAME,
    image=app_image.with_source_file(_here / "board.py"),
    resources=flyte.Resources(cpu=1, memory="2Gi"),
    port=APP_PORT,
    requires_auth=False,
    scaling=flyte.app.Scaling(replicas=(0, 1), scaledown_after=1800),
    env_vars={"RUN_MODE": "remote", "CGEN_RUNS": "/tmp/cgen-runs"},
)


# ─────────────────────────────────────────────────────────────────────────────
# Flyte plumbing
# ─────────────────────────────────────────────────────────────────────────────

def _task(name: str, env_name: str):
    if RUN_MODE == "local":
        import pipeline

        return getattr(pipeline, name)
    import flyte.remote as remote

    return remote.Task.get(f"{env_name}.{name}", project=PROJECT, domain=DOMAIN,
                           auto_version="latest")


def _produce_task():
    if RUN_MODE == "local":
        import pipeline

        return pipeline.produce
    import flyte.remote as remote

    return remote.Task.get("cgen-orch.produce", project=PROJECT, domain=DOMAIN,
                           auto_version="latest")


def _ui_url(url: str) -> str:
    try:
        return FLYTE_UI_URL.rstrip("/") + urlparse(str(url)).path
    except Exception:
        return str(url)


def _storage_creds() -> None:
    """On the host the SDK has no blob-store creds; the devbox's rustfs is on :30002.
    In an app pod FLYTE_AWS_ENDPOINT is already set and this does nothing."""
    if os.environ.get("FLYTE_AWS_ENDPOINT"):
        return
    os.environ.setdefault("FLYTE_AWS_ENDPOINT", "http://localhost:30002")
    os.environ.setdefault("FLYTE_AWS_ACCESS_KEY_ID", "rustfs")
    os.environ.setdefault("FLYTE_AWS_SECRET_ACCESS_KEY", "rustfsstorage")
    os.environ.setdefault("FLYTE_AWS_S3_ADDRESSING_STYLE", "path")


def _fetch(run) -> Path:
    """Download a finished produce run's folder. Returns the local folder.

    Not `Dir.download_sync`: in the app pod it sometimes GETs the folder prefix as an
    object first and dies on NoSuchKey before fetching anything. The folder's file
    names are deterministic, so read board.json + manifest.json and fetch exactly the
    files they imply."""
    import asyncio

    import flyte.storage

    _storage_creds()
    out = run.outputs()
    d = out[0] if hasattr(out, "__getitem__") and not isinstance(out, str) else out
    root = str(d.path).rstrip("/")
    dest = RUNS_DIR / run.name
    dest.mkdir(parents=True, exist_ok=True)

    async def get(name: str, required: bool = True) -> None:
        if (dest / name).exists():
            return
        try:
            await flyte.storage.get(f"{root}/{name}", str(dest / name))
        except Exception:
            if required:
                raise

    async def pull() -> None:
        await get("board.json")
        await get("manifest.json")
        b = Board.from_json((dest / "board.json").read_text())
        man = json.loads((dest / "manifest.json").read_text())
        names = ["final.mp4", *[f"shot_{i:02d}.mp4" for i in range(1, len(b.shots) + 1)],
                 *[f"vo_{t['shot']:02d}.wav" for t in man["timeline"] if t.get("vo_start") is not None]]
        await asyncio.gather(*(get(n) for n in names), get("music.wav", required=False))

    asyncio.run(pull())
    return dest


# ─────────────────────────────────────────────────────────────────────────────
# Board <-> UI
# ─────────────────────────────────────────────────────────────────────────────

def _rows(b: Board) -> list[list]:
    return [[s.title, float(s.seconds), s.prompt, s.vo, int(s.seed)] for s in b.shots]


def _board(brand, logline, style, music, bpm, music_seed, voice, voice_style, include_ltx, ambience,
           music_level, df) -> Board:
    rows = df.values.tolist() if hasattr(df, "values") else (df or [])
    shots = []
    for r in rows:
        if not r or not str(r[2] or "").strip():
            continue
        shots.append(Shot(title=str(r[0] or f"shot{len(shots) + 1}").strip(),
                          seconds=float(r[1] or 4), prompt=str(r[2]).strip(),
                          vo=str(r[3] or "").strip(), seed=int(float(r[4] or 7))))
    return Board(brand=brand or "Untitled", logline=logline or "", style=style or "",
                 music=music or "", shots=shots[:MAX_SHOTS], bpm=int(bpm or 0),
                 music_seed=int(music_seed or 7), voice=voice or "Ryan",
                 voice_style=voice_style or "", ambience=float(ambience) if include_ltx else 0.0,
                 music_level=float(music_level))


def _fields(b: Board) -> list:
    return [b.brand, b.logline, b.style, b.music, b.bpm, b.music_seed, b.voice, b.voice_style,
            b.ambience > 0, b.ambience or 0.35, b.music_level, _rows(b)]


def _plan_md(b: Board, last_json: str) -> str:
    prev = Board.from_json(last_json) if last_json else None
    p = plan(prev, b)
    lines = [f"**{len(b.shots)} shots, {b.planned_seconds:.0f}s planned.** "
             f"Compared with {'the last produced board' if prev else 'nothing (first run)'}:"]
    if p["shots_new"]:
        lines.append(f"- 🎬 render shots **{', '.join(map(str, p['shots_new']))}** (~2 min each)")
    if p["shots_cached"]:
        lines.append(f"- ✅ cached shots {', '.join(map(str, p['shots_cached']))}")
    lines.append(f"- 🗣 voice: {'**re-voice** (~1 min)' if p['voice_new'] else 'cached'}")
    lines.append(f"- 🎵 music: {'**new take** (~1 min)' if p['music_new'] else 'cached'}")
    ltx_level = f"{b.ambience:.0%}" if b.ambience else "muted"
    lines.append(f"- 🎚 mix: LTX shot audio **{ltx_level}** · music **{b.music_level:.0%}**")
    for w in b.warnings():
        lines.append(f"- ⚠️ {w}")
    return "\n".join(lines)


def _media(folder: Path, b: Board) -> list:
    """final video, music, then MAX_SHOTS (video, vo audio) pairs as gr.update dicts."""
    import gradio as gr

    out = [str(folder / "final.mp4"),
           str(folder / "music.wav") if (folder / "music.wav").exists() else None]
    for i in range(1, MAX_SHOTS + 1):
        shot = folder / f"shot_{i:02d}.mp4"
        vo = folder / f"vo_{i:02d}.wav"
        if i <= len(b.shots) and shot.exists():
            s = b.shots[i - 1]
            out.append(gr.update(value=str(shot), visible=True,
                                 label=f"{i:02d} {s.title} · seed {s.seed}"))
            out.append(gr.update(value=str(vo) if vo.exists() else None, visible=vo.exists(),
                                 label=f"🗣 {s.vo}"[:80]))
        else:
            out += [gr.update(value=None, visible=False), gr.update(value=None, visible=False)]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Actions
# ─────────────────────────────────────────────────────────────────────────────

def produce_click(*args):
    """Generator: (status, link, last_board_json, final, music, *slots)."""
    import gradio as gr

    *fields, last_json = args
    b = _board(*fields)
    keep = [gr.update()] * (2 + 2 * MAX_SHOTS)
    if not b.shots:
        yield ("⚠️ Add at least one shot with a prompt.", "", last_json, *keep)
        return
    p = plan(Board.from_json(last_json) if last_json else None, b)
    run = flyte.run(_produce_task(), board_json=b.to_json())
    link = f'<a href="{_ui_url(run.url)}" target="_blank">Open the report for <code>{run.name}</code></a>'
    yield (f"🎬 Submitted **[{run.name}]({_ui_url(run.url)})**: rendering shots {p['shots_new'] or 'none'}"
           f"{', voice' if p['voice_new'] else ''}{', music' if p['music_new'] else ''}. "
           "The report fills in live; the spot lands here when it's mixed.",
           link, last_json, *keep)
    run.wait(quiet=True)
    if "SUCCEEDED" not in str(run.phase):
        yield (f"❌ **[{run.name}]({_ui_url(run.url)})** ended {run.phase}. The report says why.",
               link, last_json, *keep)
        return
    folder = _fetch(run)
    man = json.loads((folder / "manifest.json").read_text())
    spill = f" Voice spills past shot(s) {man['spills']}." if man.get("spills") else ""
    yield (f"✅ **[{run.name}]({_ui_url(run.url)})**: {man['total_seconds']:.1f}s spot.{spill} Reroll or edit any shot "
           "and Produce again; only the changes render.",
           link, b.to_json(), *_media(folder, b))


def load_run(name: str):
    """Pull a finished run back into the editor (board + media)."""
    import gradio as gr

    import flyte.remote as remote

    keep_fields = [gr.update()] * 12
    keep_media = [gr.update()] * (2 + 2 * MAX_SHOTS)
    name = (name or "").strip()
    if not name:
        return ("⚠️ Paste a run name.", "", "", *keep_fields, *keep_media)
    try:
        run = remote.Run.get(name)
        folder = _fetch(run)
        b = Board.from_json((folder / "board.json").read_text())
    except Exception as e:
        return (f"❌ could not load {name}: {type(e).__name__}: {e}", "", "", *keep_fields, *keep_media)
    link = f'<a href="{_ui_url(run.url)}" target="_blank">Report for <code>{name}</code></a>'
    return (f"📂 Loaded **{name}**. Edits are planned against it.", link, b.to_json(),
            *_fields(b), *_media(folder, b))


def write_click(brief, n_shots, seconds, last_json):
    """Generator: (status, link, *fields). Drafts a board with the LLM writer task."""
    import gradio as gr

    keep = [gr.update()] * 12
    if not (brief or "").strip():
        yield ("⚠️ Type a master prompt first.", "", *keep)
        return
    run = flyte.run(_task("write_board", "cgen-writer"), brief=brief.strip(),
                    shots=int(n_shots), seconds=int(seconds), seed=random.randint(1, 99_999))
    link = f'<a href="{_ui_url(run.url)}" target="_blank">Writer run <code>{run.name}</code></a>'
    yield (f"✍️ Gemma-4 is drafting the storyboard (**{run.name}**, ~1-2 min with model load)…",
           link, *keep)
    run.wait(quiet=True)
    if "SUCCEEDED" not in str(run.phase):
        yield (f"❌ the writer ended {run.phase}; see the run's logs.", link, *keep)
        return
    out = run.outputs()
    text = out[0] if not isinstance(out, str) else out
    b = Board.from_json(str(text))
    b.ambience = 0.0  # Older deployed writers return 0.35.
    yield (f"✅ Draft ready: **{b.brand}**, {len(b.shots)} shots. Edit anything, then Produce. "
           "Press Write again for a different draft.", link, *_fields(b))


def reroll(shot_no, df):
    rows = df.values.tolist() if hasattr(df, "values") else df
    i = int(shot_no or 0) - 1
    if 0 <= i < len(rows):
        rows[i][4] = random.randint(1, 99_999)
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────

def create_demo():
    import gradio as gr

    first = concept("kite")
    theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate")
    with gr.Blocks(title="Commercial Studio", theme=theme) as demo:
        gr.Markdown("# Commercial Studio")
        gr.Markdown("## 1 · Start a storyboard")
        last = gr.State("")
        with gr.Row():
            brief = gr.Textbox(label="Master prompt: what's the commercial?", scale=5, lines=2,
                               placeholder="A 1980s infomercial for socks that never lose their pair, "
                                           "starring a very dramatic sock detective")
            with gr.Column(scale=1, min_width=160):
                n_shots = gr.Slider(3, MAX_SHOTS, 6, step=1, label="Shots")
                seconds = gr.Slider(10, 40, 24, step=1, label="Length (s)")
            write_btn = gr.Button("✍️ Write storyboard", variant="secondary", scale=1)
        with gr.Row():
            pick = gr.Dropdown(list(CONCEPTS), value="kite", label="Preset concept", scale=2)
            load_btn = gr.Button("Load concept", scale=1)
            run_name = gr.Textbox(label="Finished Flyte run ID", placeholder="r46hd4…", scale=2)
            open_btn = gr.Button("Open run", scale=1)
        gr.Markdown("## 2 · Edit storyboard")
        with gr.Row():
            brand = gr.Textbox(first.brand, label="Brand")
            logline = gr.Textbox(first.logline, label="Logline")
        style = gr.Textbox(first.style, label="Style bible (appended to every shot)", lines=2)
        with gr.Group():
            gr.Markdown("### Final audio mix")
            with gr.Row():
                include_ltx = gr.Checkbox(label="Include LTX-generated shot audio", value=False,
                                          info="Leave off for voiceover and music only.")
                ambience = gr.Slider(0.05, 1, 0.35, step=0.05, label="LTX level when enabled")
                music_level = gr.Slider(0, 1, first.music_level, step=0.05, label="Music level")
        shots = gr.Dataframe(
            value=_rows(first), headers=COLS, datatype=["str", "number", "str", "str", "number"],
            col_count=(5, "fixed"), row_count=(len(first.shots), "dynamic"), interactive=True,
            wrap=True, label=f"Shots (up to {MAX_SHOTS}). Edit any cell; add or delete rows.",
            column_widths=["8%", "7%", "50%", "27%", "8%"])
        with gr.Row():
            shot_no = gr.Number(1, precision=0, label="Shot #", scale=1)
            reroll_btn = gr.Button("🎲 Reroll that shot (new seed)", scale=2)
            plan_btn = gr.Button("🧮 Plan (what will render?)", scale=2)
        with gr.Accordion("Voice and music", open=True):
            with gr.Row():
                voice = gr.Dropdown(list(VOICES), value=first.voice, label="Voice")
                voice_style = gr.Textbox(first.voice_style, label="Delivery (instruction to the voice)",
                                         scale=3)
            gr.Markdown("One music track under the whole spot. Edit the brief to reprompt it, "
                        "or keep the brief and roll a new take.")
            with gr.Row():
                music = gr.Textbox(first.music, label="Music brief (instrumental)", scale=3)
                bpm = gr.Number(first.bpm, precision=0, label="BPM (0 = auto)")
                music_seed = gr.Number(first.music_seed, precision=0, label="Music seed")
                music_btn = gr.Button("🎲 New music take")
        gr.Markdown("## 3 · Review and produce")
        plan_md = gr.Markdown(_plan_md(first, ""))
        produce_btn = gr.Button("🎬 Produce", variant="primary")
        status = gr.Markdown()
        link = gr.HTML()
        with gr.Row():
            final = gr.Video(label="Final commercial", interactive=False, scale=3)
            bed = gr.Audio(label="Music only", interactive=False, scale=2)
        gr.Markdown("### Raw shots and voiceover\nRaw clips keep their original LTX audio even when muted in the final commercial.")
        slots = []
        for row in range(0, MAX_SHOTS, 4):
            with gr.Row():
                for i in range(row, row + 4):
                    with gr.Column(min_width=200):
                        v = gr.Video(interactive=False, visible=False, height=180)
                        a = gr.Audio(interactive=False, visible=False)
                        slots += [v, a]

        fields = [brand, logline, style, music, bpm, music_seed, voice, voice_style,
                  include_ltx, ambience, music_level, shots]
        media = [final, bed, *slots]

        write_btn.click(write_click, [brief, n_shots, seconds, last], [status, link, *fields]).then(
            _plan_md_ui, [*fields, last], plan_md)
        load_btn.click(lambda n: _fields(concept(n)), pick, fields).then(
            _plan_md_ui, [*fields, last], plan_md)
        reroll_btn.click(reroll, [shot_no, shots], shots).then(
            _plan_md_ui, [*fields, last], plan_md)
        music_btn.click(lambda: random.randint(1, 99_999), None, music_seed).then(
            _plan_md_ui, [*fields, last], plan_md)
        for control in (include_ltx, ambience, music_level):
            control.input(_plan_md_ui, [*fields, last], plan_md, show_progress="hidden")
        plan_btn.click(_plan_md_ui, [*fields, last], plan_md)
        produce_btn.click(produce_click, [*fields, last], [status, link, last, *media]).then(
            _plan_md_ui, [*fields, last], plan_md)
        open_btn.click(load_run, run_name, [status, link, last, *fields, *media]).then(
            _plan_md_ui, [*fields, last], plan_md)
    return demo


def _plan_md_ui(*args):
    *fields, last_json = args
    return _plan_md(_board(*fields), last_json)


@env.server
def studio_server():
    flyte.init_in_cluster(project=PROJECT, domain=DOMAIN)
    create_demo().queue().launch(server_name="0.0.0.0", server_port=APP_PORT,
                                 allowed_paths=[str(RUNS_DIR)], show_error=True)


if __name__ == "__main__":
    flyte.init_from_config(root_dir=_here)
    if "--deploy" in sys.argv:
        app = flyte.with_servecontext(interactive_mode=True).serve(env)
        print(f"Commercial Studio deployed: {app.url}")
    else:
        create_demo().queue().launch(server_name="0.0.0.0", server_port=APP_PORT,
                                     allowed_paths=[str(RUNS_DIR)], show_error=True)
