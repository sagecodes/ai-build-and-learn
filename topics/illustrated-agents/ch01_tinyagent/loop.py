"""Chapter 1: what an agent is, built as TinyAgent in a grid world.

The book's definition: an agent perceives its environment through sensors and acts on it
through actuators; the agent program decides which action follows which perception. Here:

  environment  a grid world with walls, keys, locked doors and a goal   (worlds.py)
  sensors      look(): position, what it holds, the map                 (a tool)
  actuators    move(direction, steps)                                   (a tool)
  program      an LLM in a loop (tinyagent.py), or, as a control, a random walker

Each episode (one agent on one level) runs as its own Flyte action, so every run is
inspectable on its own in the UI; the chapter task fans them out and replays them.

    python -m ch01_tinyagent.loop --repeats 1          # locally, against the host vLLM URL
    flyte run pipeline.py ch01_tinyagent
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics

import report as R
import worlds as W
from brain import Brain
from config import worker_env
from tinyagent import TinyAgent, Trajectory, gather_limited

SYSTEM = """You control a robot in a grid world. Your goal is to reach the cell marked G.
Use the tools: `look` describes what you can see, `move` walks in a straight line.
Rows count down from 0 at the top, columns count right from 0 at the left, so "up" is
row - 1 and "right" is col + 1. Walls (#) block you. A locked door (R or B) opens only if
you walk into it holding the key of the same colour; step on a key (r or b) to pick it up.
Plan the route on the map before moving, and prefer moving several steps at once."""

AGENTS = {
    "random": "random walker (no brain: a control)",
    "llm": "TinyAgent, reasoning off",
    "llm-think": "TinyAgent, reasoning low",
}
MAX_TURNS = 30


def _frames_json(world: W.GridWorld) -> list[dict]:
    return [{"pos": list(f.pos), "grid": f.grid, "keys": f.keys, "event": f.event} for f in world.frames]


async def _run_llm(world: W.GridWorld, effort: str) -> tuple[Trajectory, list[int]]:
    brain = Brain(concurrency=1)
    marks: list[int] = []  # world frame count after each turn: lines a replay frame up with a step

    def on_step(traj: Trajectory) -> None:
        marks.append(len(world.frames))

    agent = TinyAgent(brain, world.tools(), SYSTEM, effort=effort, max_turns=MAX_TURNS,
                      max_tokens=8192, on_step=on_step, done=lambda: world.reached)
    traj = await agent.run("Reach the goal G.\n\n" + world.describe())
    return traj, marks


def _run_random(world: W.GridWorld, seed: int) -> Trajectory:
    """Same actuators, same budget of MAX_TURNS moves, no perception used at all."""
    from tinyagent import Step
    rng = random.Random(seed)
    traj = Trajectory(task="random walk")
    for turn in range(1, MAX_TURNS + 1):
        d, n = rng.choice(list(W.DIRS)), rng.randint(1, 3)
        traj.steps.append(Step("act", tool="move", args={"direction": d, "steps": n}, turn=turn))
        world.move(d, n)
        traj.tool_calls += 1
        traj.turns = turn
        if world.reached:
            traj.stopped = "done"
            break
    else:
        traj.stopped = "max_turns"
    return traj


@worker_env.task
async def episode(level: str, agent: str, seed: int = 0) -> str:
    """One agent, one level, start to finish. Returns everything the replay needs."""
    world = W.GridWorld(level)
    marks: list[int] = []
    if agent == "random":
        traj = _run_random(world, seed)
    else:
        traj, marks = await _run_llm(world, "off" if agent == "llm" else "low")
    return json.dumps({
        "level": level, "agent": agent, "seed": seed, "reached": world.reached,
        "moves": world.moves, "optimal": world.optimal_steps(), "bumps": world.bumps,
        "frames": _frames_json(world), "marks": marks, "trajectory": json.loads(traj.to_json()),
    })


# ── the report ──────────────────────────────────────────────────────────────────

def _frame(d: dict) -> W.Frame:
    return W.Frame(tuple(d["pos"]), d["grid"], d["keys"], d["event"])


def replay(ep: dict, title: str) -> str:
    """Scrub through one episode turn by turn: the world after the turn, beside what the
    agent thought and did in it."""
    traj = Trajectory.from_json(json.dumps(ep["trajectory"]))
    frames = ep["frames"]
    marks = ep["marks"] or list(range(1, len(frames) + 1))
    pages, caps = [], []
    by_turn: dict[int, list] = {}
    for s in traj.steps:
        by_turn.setdefault(s.turn, []).append(s)
    start = W.Frame(tuple(frames[0]["pos"]), frames[0]["grid"], [], "")
    pages.append(R.row(W.svg(start, [tuple(frames[0]["pos"])]),
                       '<div style="max-width:520px">' + R.step_card(traj.steps[0]) + "</div>"))
    caps.append("turn 0: the task, and the first look at the world")
    for t, upto in enumerate(marks, start=1):
        f = frames[min(upto, len(frames)) - 1]
        trail = [tuple(x["pos"]) for x in frames[:upto]]
        cards = "".join(R.step_card(s, max_chars=500) for s in by_turn.get(t, []) if s.kind != "observe")
        events = [x["event"] for x in frames[(marks[t - 2] if t > 1 else 1):upto] if x["event"]]
        ev = f'<div style="color:{R.AQUA};font-size:12px;margin:4px 0">world: {R.esc(" → ".join(events[-6:]))}</div>' \
            if events else ""
        pages.append(R.row(W.svg(_frame(f), trail), f'<div style="max-width:520px">{cards}{ev}</div>'))
        caps.append(f"turn {t}: robot at row {f['pos'][0]}, col {f['pos'][1]}, "
                    f"holding {', '.join(W.KEY_NAMES[k] for k in f['keys']) or 'nothing'}")
    return R.slider(pages, caps, title=title, interval_ms=1100)


def _stats(eps: list[dict]) -> dict:
    ok = [e for e in eps if e["reached"]]
    traj = [e["trajectory"] for e in eps]
    return {
        "n": len(eps), "success": len(ok) / len(eps),
        "moves": statistics.mean(e["moves"] for e in ok) if ok else None,
        "excess": statistics.mean(e["moves"] / e["optimal"] for e in ok) if ok else None,
        "bumps": statistics.mean(e["bumps"] for e in eps),
        "calls": statistics.mean(t["tool_calls"] for t in traj),
        "turns": statistics.mean(t["turns"] for t in traj),
        "tokens": statistics.mean(t["completion_tokens"] for t in traj),
        "seconds": statistics.mean(t["seconds"] for t in traj),
    }


def _story(stats: dict[str, dict], levels: list[str], eps: list[dict]) -> list[str]:
    """What to notice, written from the measured numbers only."""
    pts = []
    rnd, llm, think = stats["random"], stats["llm"], stats["llm-think"]
    n = llm["n"]
    pts.append(f"The random walker, with the same move tool and the same {MAX_TURNS}-move budget, reached the "
               f"goal in {R.pct(rnd['success'])} of {rnd['n']} episodes; TinyAgent with reasoning off reached it "
               f"in {R.pct(llm['success'])} of {n}, and with reasoning low in {R.pct(think['success'])}. The only "
               "difference between them is the agent program: what turns a perception into an action.")
    for lv in levels:
        sub = {a: [e for e in eps if e["level"] == lv and e["agent"] == a] for a in AGENTS}
        s_off = sum(e["reached"] for e in sub["llm"]) / max(1, len(sub["llm"]))
        s_low = sum(e["reached"] for e in sub["llm-think"]) / max(1, len(sub["llm-think"]))
        if s_low - s_off >= 0.5:
            pts.append(f"<b>{lv}</b>: thinking first mattered here ({R.pct(s_off)} → {R.pct(s_low)} success).")
        elif s_off - s_low >= 0.5:
            pts.append(f"<b>{lv}</b>: reasoning off did better than reasoning low ({R.pct(s_off)} vs {R.pct(s_low)}).")
    if llm["excess"] and think["excess"]:
        pts.append(f"When they did reach the goal, the agents walked {llm['excess']:.2f}x (off) and "
                   f"{think['excess']:.2f}x (low) the shortest route, and bumped into walls or locked doors "
                   f"{llm['bumps']:.1f} and {think['bumps']:.1f} times per episode. Bumps are the agent "
                   "learning about the world the hard way: the observation after a failed move is new information.")
    cpt = {k: statistics.mean(e["trajectory"]["tool_calls"] / max(1, e["trajectory"]["turns"])
                              for e in eps if e["agent"] == k) for k in ("llm", "llm-think")}
    one_shot = sum(1 for e in eps if e["agent"] != "random" and e["reached"] and e["trajectory"]["turns"] == 1)
    pts.append(f"Tool calls per turn: {cpt['llm']:.1f} with reasoning off, {cpt['llm-think']:.1f} with it low. "
               "Several calls in one turn means the agent committed to a stretch of route before seeing what "
               f"happened; {one_shot} episode(s) planned the entire route in a single turn and never looked again.")
    pts.append(f"Thinking costs tokens: {think['tokens']:.0f} completion tokens per episode with reasoning low vs "
               f"{llm['tokens']:.0f} with it off, and {think['seconds']:.0f}s vs {llm['seconds']:.0f}s.")
    return pts


LOOP_SVG = """<svg width="560" height="170" viewBox="0 0 560 170" style="max-width:100%">
<defs><marker id="ah" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
<path d="M0,0 L8,4 L0,8 z" fill="#c3c2b7"/></marker></defs>
<rect x="10" y="55" width="150" height="60" rx="8" fill="#1a1a19" stroke="#199e70"/>
<text x="85" y="80" fill="#f0efec" font-size="14" text-anchor="middle">environment</text>
<text x="85" y="100" fill="#898781" font-size="11" text-anchor="middle">the grid world</text>
<rect x="400" y="55" width="150" height="60" rx="8" fill="#1a1a19" stroke="#9085e9"/>
<text x="475" y="80" fill="#f0efec" font-size="14" text-anchor="middle">agent program</text>
<text x="475" y="100" fill="#898781" font-size="11" text-anchor="middle">LLM (Qwen4) in a loop</text>
<path d="M160,70 C260,20 300,20 400,70" stroke="#c3c2b7" fill="none" marker-end="url(#ah)"/>
<text x="280" y="30" fill="#199e70" font-size="12" text-anchor="middle">sensors: look() + tool results (perceive)</text>
<path d="M400,100 C300,150 260,150 160,100" stroke="#c3c2b7" fill="none" marker-end="url(#ah)"/>
<text x="280" y="160" fill="#d95926" font-size="12" text-anchor="middle">actuators: move(direction, steps) (act)</text>
</svg>"""


async def main(argv: list[str] | None = None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="open-room,maze,key-door,two-keys")
    ap.add_argument("--repeats", type=int, default=3, help="episodes per (level, agent)")
    ap.add_argument("--parallel", type=int, default=6, help="episodes running at once")
    a = ap.parse_args(argv or [])
    levels = a.levels.split(",")
    jobs = [(lv, ag, s) for lv in levels for ag in AGENTS for s in range(a.repeats)]
    done: list[dict] = []

    head = [R.intro(
        "<b>An agent</b> is anything that perceives its environment through <b>sensors</b> and acts on it "
        "through <b>actuators</b>. TinyAgent is that definition in ~150 lines: the LLM reads what its sensors "
        "returned, writes a tool call, the tool changes the world, and the result is the next perception. "
        "Here it drives a robot through four grid levels, and a random walker with the same actuators is the "
        "control: same body, no brain."), LOOP_SVG]

    async def one(job):
        lv, ag, s = job
        ep = json.loads(await episode(lv, ag, s))
        done.append(ep)
        R.live(*head, R.progress(f"{len(done)} of {len(jobs)} episodes done (each its own Flyte action)",
                                 len(done) / len(jobs)))
        return ep

    R.live(*head, R.progress(f"starting {len(jobs)} episodes", 0))
    await gather_limited([one(j) for j in jobs], limit=a.parallel)

    stats = {ag: _stats([e for e in done if e["agent"] == ag]) for ag in AGENTS}
    parts = list(head)

    # What the LLM is actually shown: the tool schemas generated from two Python functions.
    w = W.GridWorld(levels[0])
    parts.append(R.h3("What the agent program receives"))
    parts.append(R.explain(
        how="TinyAgent turns two typed, documented Python functions into the JSON schemas below. This plus the "
            "system prompt and the conversation so far is all the LLM ever sees: it never touches the world, "
            "it only writes text that names a tool and its arguments."))
    parts.append(R.row(R.text(json.dumps([t.schema() for t in w.tools()], indent=1)[:2400]),
                       R.text(SYSTEM)))

    # Replays: the hardest level, one per agent program.
    hard = levels[-1]
    parts.append(R.h3(f"Replay: the {hard} level, turn by turn"))
    parts.append(R.explain(
        how="Press Play or drag the slider. Left: the world after the turn (blue = cells walked so far). "
            "Right: what the agent thought (🧠, click to expand), the tool call it made (🔧), and what changed in "
            "the world. Every turn is one trip around the loop above."))
    for ag in ("llm-think", "llm"):
        cands = [e for e in done if e["level"] == hard and e["agent"] == ag]
        if cands:
            best = max(cands, key=lambda e: (e["reached"], -e["moves"]))
            parts.append(replay(best, f"{AGENTS[ag]} · {'reached the goal' if best['reached'] else 'did not finish'}"
                                      f" in {best['moves']} moves (shortest: {best['optimal']})"))
    rnd = [e for e in done if e["level"] == hard and e["agent"] == "random"]
    if rnd:
        e = rnd[0]
        trail = [tuple(x["pos"]) for x in e["frames"]]
        parts.append(R.row(W.svg(_frame(e["frames"][-1]), trail),
                           R.intro(f"The random walker on the same level after {MAX_TURNS} moves: "
                                   f"{'reached the goal' if e['reached'] else 'never reached the goal'}, "
                                   f"bumped {e['bumps']} times. Its trail is the blue wash.")))

    # The scoreboard.
    parts.append(R.h3("Every episode"))
    rows, tips, vals = [], [], []
    for ag in AGENTS:
        vals.append([sum(e["reached"] for e in done if e["level"] == lv and e["agent"] == ag)
                     / max(1, sum(1 for e in done if e["level"] == lv and e["agent"] == ag)) for lv in levels])
        tips.append([f"{AGENTS[ag]} on {lv}" for lv in levels])
        s = stats[ag]
        rows.append([AGENTS[ag], R.pct(s["success"]), f"{s['excess']:.2f}x" if s["excess"] else "n/a",
                     f"{s['bumps']:.1f}", f"{s['calls']:.1f}", f"{s['tokens']:,.0f}", f"{s['seconds']:.0f}s"])
    parts.append(R.row(
        R.heatmap(list(AGENTS.values()), levels, vals, title=f"success rate ({a.repeats} episodes per cell)", tips=tips),
        R.table(["agent program", "reached goal", "moves / shortest", "bumps", "tool calls", "tokens out", "time"],
                rows, caption="per episode, averaged; moves / shortest counts only episodes that reached the goal")))
    parts.append(R.takeaways(_story(stats, levels, done)))
    for ag in ("llm", "llm-think"):
        for e in [x for x in done if x["agent"] == ag][:len(levels)]:
            parts.append(R.trajectory(Trajectory.from_json(json.dumps(e["trajectory"])),
                                      title=f"{AGENTS[ag]} on {e['level']}", open_=False))
    return parts


if __name__ == "__main__":
    import pathlib
    import sys
    out = asyncio.run(main(sys.argv[1:]))
    pathlib.Path("ch01_smoke.html").write_text(R.STYLE + "".join(out))
    print("wrote ch01_smoke.html")
