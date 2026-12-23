"""Chapter 9: multi-modal understanding, and TinyAgent with eyes.

  1. encoding     an image becomes a grid of patches, and patches become tokens: measured on
                  Qwen4 itself, by sending the same photo at five sizes and reading back how
                  many prompt tokens it cost
  2. connecting   CLIP (a small open model, on CPU) embeds images and captions in one space;
                  every image scored against every caption
  3. TinyAgent    the chapter 1 robot again, but its `look` now returns a picture of the
                  world instead of the text map. Same levels, text eyes vs camera eyes

    python -m ch09_multimodal.vision --repeats 1
    flyte run pipeline.py ch09_multimodal
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import statistics
from typing import Literal

import report as R
import worlds as W
from brain import Brain
from tinyagent import Step, TinyAgent, Trajectory, gather_limited, tool

CLIP_ID = "openai/clip-vit-base-patch32"
PHOTOS = ["astronaut", "coffee", "chelsea", "rocket", "horse", "camera"]   # skimage.data, public domain / CC0
CAPTIONS = ["an astronaut in a spacesuit", "a cup of coffee", "a cat", "a rocket on a launch pad",
            "a drawing of a horse", "a man holding a camera"]
DISTRACTORS = ["a dog", "a cup of tea", "a satellite in space", "a person taking a selfie"]  # near misses
SIZES = [224, 448, 672, 896, 1344]
LEVELS = ["open-room", "key-door", "two-keys"]
EYES = """You control a robot in a grid world, seen from above. Your goal is the green square.
In the pictures: you are the orange circle; grey squares are walls; light squares are floor; a red or blue
diamond is a key; a red or blue square is a locked door that opens if you walk into it holding the key of
its colour. Step on a key to pick it up. Count squares carefully before moving: `move` walks in a straight
line and stops at walls."""


def _photo(name: str):
    import numpy as np
    from PIL import Image
    from skimage import data
    arr = getattr(data, name)()
    if arr.dtype == bool:  # the horse is a black-and-white silhouette
        arr = (~arr).astype("uint8") * 255
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, -1)
    return Image.fromarray(arr[..., :3])


def _b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _img_tag(b64: str, w: int = 160) -> str:
    return f'<img src="data:image/png;base64,{b64}" style="width:{w}px;border-radius:4px">'


# ── 1. encoding ─────────────────────────────────────────────────────────────────

def patch_grid(img, patch: int = 32, show: int = 448) -> str:
    """The photo with the ViT patch grid drawn on, as a vision encoder first cuts it up."""
    from PIL import ImageDraw
    im = img.convert("RGB").resize((show, show))
    d = ImageDraw.Draw(im)
    for x in range(0, show, patch):
        d.line([(x, 0), (x, show)], fill=(255, 200, 0), width=1)
        d.line([(0, x), (show, x)], fill=(255, 200, 0), width=1)
    return _img_tag(_b64(im), 300)


async def image_tokens(brain: Brain, img) -> list[tuple[int, int]]:
    """Prompt tokens an image costs Qwen4 at each size: (with image) minus (text only)."""
    q = [{"type": "text", "text": "Describe this image in one word."}]
    base = await brain.chat([{"role": "user", "content": q}], max_tokens=1)
    probe = _b64(img.convert("RGB").resize((64, 64)))
    try:
        await brain.chat([{"role": "user", "content": q + [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{probe}"}}]}],
                         max_tokens=1)
    except Exception as e:  # noqa: BLE001
        if "image" in str(e).lower():
            raise RuntimeError("The vLLM server is running text-only (it was deployed with --language-model-only, e.g. "
                               "by ../qwen4/rl/serve_adapter.py). Chapter 9 needs images: redeploy the base server "
                               "with `cd ../qwen4/serve && python vllm_server.py`.") from e
        raise
    out = []
    for s in SIZES:
        b = _b64(img.convert("RGB").resize((s, s)))
        r = await brain.chat([{"role": "user", "content": q + [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}"}}]}],
                             max_tokens=1)
        out.append((s, r.prompt_tokens - base.prompt_tokens))
    return out


# ── 2. connecting ───────────────────────────────────────────────────────────────

def clip_matrix(imgs) -> tuple[list[list[float]], float, list[float]]:
    """Cosine similarity of every photo with every caption (the right six plus four near misses).
    Returns the matrix, top-1 accuracy, and each photo's margin: right caption minus best wrong one."""
    import torch
    from transformers import CLIPModel, CLIPProcessor
    model, proc = CLIPModel.from_pretrained(CLIP_ID), CLIPProcessor.from_pretrained(CLIP_ID)
    with torch.no_grad():
        inp = proc(text=CAPTIONS + DISTRACTORS, images=imgs, return_tensors="pt", padding=True)
        out = model(**inp)
        im = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        tx = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        m = (im @ tx.T).tolist()
    acc = statistics.mean(int(max(range(len(row)), key=row.__getitem__) == i) for i, row in enumerate(m))
    margins = [row[i] - max(v for j, v in enumerate(row) if j != i) for i, row in enumerate(m)]
    return m, acc, margins


# ── 3. TinyAgent with eyes ──────────────────────────────────────────────────────

def vision_tools(world: W.GridWorld, agent_ref: list) -> list:
    @tool
    def move(direction: Literal["up", "down", "left", "right"], steps: int = 1) -> str:
        """Walk in a straight line; stops at walls, locked doors, or the goal. You get a new picture after.

        Args:
            direction: up, down, left or right
            steps: how many squares, 1 to 10
        """
        res = world.move(direction, steps).split("\n\n")[0]   # events only: no coordinates, no text map
        agent_ref[0].attachments.append(base64.b64encode(W.png(world.frames[-1])).decode())
        return res + (" You reached the goal!" if world.reached else "")

    return [move]


async def episode(brain: Brain, level: str, eyes: str, seed: int) -> dict:
    world = W.GridWorld(level)
    if eyes == "text":
        from ch01_tinyagent.loop import SYSTEM
        agent = TinyAgent(brain, world.tools(), SYSTEM, max_turns=30, done=lambda: world.reached, max_tokens=4096)
        traj = await agent.run("Reach the goal G.\n\n" + world.describe())
    else:
        ref: list = [None]
        agent = TinyAgent(brain, vision_tools(world, ref), EYES, max_turns=30, done=lambda: world.reached, max_tokens=4096)
        ref[0] = agent
        first = base64.b64encode(W.png(world.frames[0])).decode()
        msgs = [{"role": "system", "content": EYES}, {"role": "user", "content": [
            {"type": "text", "text": "Reach the green square. Here is the world now:"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{first}"}}]}]
        traj = await agent.run("Reach the green square (picture attached).", messages=msgs)
    return {"level": level, "eyes": eyes, "seed": seed, "reached": world.reached, "moves": world.moves,
            "bumps": world.bumps, "optimal": world.optimal_steps(), "prompt_tokens": traj.prompt_tokens,
            "turns": traj.turns, "frames": [{"pos": list(f.pos), "grid": f.grid, "keys": f.keys, "event": f.event}
                                            for f in world.frames],
            "traj": json.loads(Trajectory(task=traj.task, steps=[Step(s.kind, s.text, s.tool, s.args, s.turn)
                                                                  for s in traj.steps], answer=traj.answer,
                                          turns=traj.turns, tool_calls=traj.tool_calls,
                                          completion_tokens=traj.completion_tokens, seconds=traj.seconds,
                                          stopped=traj.stopped).to_json())}


async def main(argv: list[str] | None = None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args(argv or [])
    brain = Brain(concurrency=16)
    head = [R.intro(
        "A multi-modal LLM reads more than text. An image goes through a vision encoder that cuts it into patches "
        "and turns each patch into vectors the language model can read like tokens. This chapter measures what "
        "that costs, looks at how images and text end up in one space, and then gives TinyAgent a camera.")]
    R.live(*head, R.progress("measuring image tokens on Qwen4", 0.05))
    imgs = [_photo(p) for p in PHOTOS]
    toks = await image_tokens(brain, imgs[0])
    parts = list(head)

    parts.append(R.h3("1. Encoding: an image becomes tokens"))
    parts.append(R.row(
        f'<div>{patch_grid(imgs[0])}<div style="font-size:12px;color:{R.INK2}">a 448-pixel image cut into '
        f'32-pixel patches: {(448 // 32) ** 2} patches (Qwen4\'s own encoder uses its own patch size and merges '
        "neighbours)</div></div>",
        R.line_chart({"Qwen4": [(s * s / 1e6, t) for s, t in toks]}, "prompt tokens one image costs Qwen4",
                     "megapixels (square image)", "tokens", markers=True, width=460)))
    per_mp = (toks[-1][1] - toks[0][1]) / ((SIZES[-1] ** 2 - SIZES[0] ** 2) / 1e6)
    parts.append(R.explain(how="Measured, not looked up: the same photo was sent at " + ", ".join(f"{s}px" for s in SIZES)
                               + " and the server's prompt-token count compared with the text alone.",
                           notice=f"{SIZES[0]}px cost {toks[0][1]} tokens and {SIZES[-1]}px cost {toks[-1][1]:,}: about "
                                  f"{per_mp:,.0f} tokens per extra megapixel. Image tokens scale with the area, so an "
                                  "agent that looks at full-size screenshots every step fills its context fast."))

    R.live(*parts, R.progress("CLIP: images and captions in one space", 0.25))
    matrix, acc, margins = clip_matrix(imgs)
    lo, hi = min(min(r) for r in matrix), max(max(r) for r in matrix)
    closest = min(range(len(PHOTOS)), key=lambda i: margins[i])
    rival = max((j for j in range(len(CAPTIONS + DISTRACTORS)) if j != closest), key=lambda j: matrix[closest][j])
    parts.append(R.h3("2. Connecting modalities: one space for images and text"))
    thumbs = "".join(f'<div style="text-align:center">{_img_tag(_b64(im.convert("RGB").resize((96, 96))), 72)}'
                     f'<div style="font-size:11px;color:{R.INK2}">{p}</div></div>' for p, im in zip(PHOTOS, imgs))
    parts.append(f'<div class="row" style="gap:8px">{thumbs}</div>')
    parts.append(R.heatmap(PHOTOS, CAPTIONS + DISTRACTORS, matrix, title=f"{CLIP_ID}: cosine similarity of photo and caption "
                           "(the last four captions are near misses)", fmt="{:.2f}", color=R.GREEN, low=R.SURFACE,
                           vmin=lo, vmax=hi, cell=70))
    parts.append(R.explain(how="CLIP has an image encoder and a text encoder trained so that a photo and its caption "
                               "land close together. Each row is one photo, scored against all six captions.",
                           notice=f"The right caption won for {acc:.0%} of the photos. The narrowest call was "
                                  f"<b>{PHOTOS[closest]}</b>: its own caption beat “{(CAPTIONS + DISTRACTORS)[rival]}” by only "
                                  f"{margins[closest]:.3f} in cosine similarity. This contrastive trick is "
                                  "the 'connecting' step: once images live in the same space as text, a language model "
                                  "can be taught to read them."))

    R.live(*parts, R.progress("TinyAgent: text eyes vs camera eyes", 0.45))
    jobs = [(lv, e, s) for lv in LEVELS for e in ("text", "camera") for s in range(a.repeats)]
    eps = await gather_limited([episode(brain, *j) for j in jobs], limit=12)
    parts.append(R.h3("3. TinyAgent with eyes"))
    succ = {(lv, e): statistics.mean(x["reached"] for x in eps if x["level"] == lv and x["eyes"] == e)
            for lv in LEVELS for e in ("text", "camera")}
    ptok = {e: statistics.mean(x["prompt_tokens"] / max(1, x["turns"]) for x in eps if x["eyes"] == e) for e in ("text", "camera")}
    tot = {e: statistics.mean(x["reached"] for x in eps if x["eyes"] == e) for e in ("text", "camera")}
    bumps = {e: statistics.mean(x["bumps"] for x in eps if x["eyes"] == e) for e in ("text", "camera")}
    parts.append(R.row(
        R.heatmap(["text map (chapter 1)", "camera (picture only)"], LEVELS,
                  [[succ[lv, e] for lv in LEVELS] for e in ("text", "camera")], title=f"reached the goal ({a.repeats} runs per cell)"),
        f'<div><div style="font-size:12px;color:{R.INK2}">what the camera agent sees</div>{_img_tag(_b64(_png_img(W.GridWorld(LEVELS[-1]).frames[0])), 300)}</div>',
        R.text(W.GridWorld(LEVELS[-1]).describe())))
    cam = [x for x in eps if x["eyes"] == "camera"]
    best = max(cam, key=lambda x: (x["reached"], -x["bumps"])) if cam else None
    if best:
        pages, caps = [], []
        tr = Trajectory.from_json(json.dumps(best["traj"]))
        acts = [s for s in tr.steps if s.kind == "act"]
        for i, f in enumerate(best["frames"]):
            pages.append(W.svg(W.Frame(tuple(f["pos"]), f["grid"], f["keys"]), [tuple(x["pos"]) for x in best["frames"][:i + 1]]))
            caps.append(f"step {i}: {f['event']}")
        parts.append(R.slider(pages, caps, title=f"a camera run on {best['level']}: "
                                                 f"{'reached the goal' if best['reached'] else 'did not finish'} in {best['moves']} moves "
                                                 f"(shortest {best['optimal']}), {len(acts)} tool calls", interval_ms=700))
    parts.append(R.explain(how="Both agents have the same body (move), the same levels and the same budget. The text "
                               "agent reads coordinates and an ASCII map; the camera agent gets a fresh picture after "
                               "every move and nothing else: no coordinates, no map.",
                           notice=f"Reached the goal: text {R.pct(tot['text'])}, camera {R.pct(tot['camera'])}; bumps per "
                                  f"episode {bumps['text']:.1f} vs {bumps['camera']:.1f}. Prompt tokens per turn: "
                                  f"{ptok['text']:,.0f} (text) vs {ptok['camera']:,.0f} (camera): every picture stays in "
                                  "the context and is paid for again on every later turn."))
    n = a.repeats * len(LEVELS)
    parts.append(R.takeaways([
        f"An image is tokens too: {toks[0][1]} tokens at {SIZES[0]}px, {toks[-1][1]:,} at {SIZES[-1]}px, growing with its area.",
        f"Contrastive training puts images and captions in one space: CLIP matched {acc:.0%} of these photos to their caption.",
        f"Given only pictures, TinyAgent reached the goal {R.pct(tot['camera'])} of the time vs {R.pct(tot['text'])} "
        f"with the text map ({n} episodes each: {R.gap_words(tot['text'], tot['camera'], R.se_prop(0.5, n) * 1.41)}).",
        "Seeing is not the same as locating: counting squares in a picture is harder for the model than reading "
        "coordinates, which is why GUI agents are often given element labels or coordinates next to the screenshot.",
    ]))
    return parts


def _png_img(frame):
    from PIL import Image
    return Image.open(io.BytesIO(W.png(frame)))


if __name__ == "__main__":
    import pathlib
    import sys
    out = asyncio.run(main(sys.argv[1:]))
    pathlib.Path("ch09_smoke.html").write_text(R.STYLE + "".join(out))
    print("wrote ch09_smoke.html")
