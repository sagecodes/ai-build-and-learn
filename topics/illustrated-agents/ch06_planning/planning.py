"""Chapter 6: planning and reflection, in the dark.

Chapter 1's agent could see the whole map, so a plan was just a route. Here it sees only a
5x5 window around itself (`fog=True`), so a plan made at the start is a guess about cells
it has never seen. Four ways to cope, each run on the same levels:

  ReAct              think one line, act, look at the result, repeat
  plan-then-execute  write the whole route as a list of moves up front, then run it blind
  plan + replan      run the plan, but stop and plan again when something surprises it
                     (a wall, a locked door, the end of the plan)
  Reflexion          ReAct with up to three attempts: after a failed attempt it writes itself a
                     lesson (with the map as far as it saw it), and later attempts read every lesson

    python -m ch06_planning.planning --repeats 1
    flyte run pipeline.py ch06_planning
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics

import report as R
import worlds as W
from brain import Brain
from tinyagent import Step, TinyAgent, Trajectory, gather_limited

LEVELS = ["maze", "two-keys", "dark-keys"]
STRATEGIES = ["ReAct", "plan-then-execute", "plan + replan", "Reflexion"]
COLORS = dict(zip(STRATEGIES, (R.BLUE, R.RED, R.YELLOW, R.GREEN)))
RULES = ("You control a robot in a grid world and must reach the goal G. You only see a 5x5 window around "
         "yourself; '?' cells are unknown. Rows count down from 0, columns right from 0: up = row - 1, "
         "right = col + 1. Walls (#) block you. A locked door (R/B) opens if you walk into it holding the key of "
         "its colour; step on a key (r/b) to pick it up.")
REACT = RULES + " Before every move, write one short line of reasoning, then call a tool."
PLAN = (RULES + "\n\nWrite a plan: the full list of moves you intend to make, in order, as JSON: "
        '[{"direction": "right", "steps": 3}, ...]. If the goal is not visible, '
        "guess a full route through the unknown cells toward where it probably is; the plan should reach the goal, "
        "not stop at the edge of what you can see. Reply with the JSON list only.")
REFLECT = ("You attempted this grid-world level and did not reach the goal. Here is what you did and what happened:"
           "\n\n{log}\n\nThe map as far as you saw it (start was row 1, col 1; '?' = never seen):\n{map}\n\nWrite 2-3 sentences of advice to yourself for the next attempt: what you learned about the "
           "layout (where walls, keys, doors and the goal are, by row and column) and the route to try next. Be concrete.")
MAX_MOVES = 16        # tool calls / plan steps per attempt: about what ReAct needs, so it sometimes runs out


def _parse_plan(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text, re.S)
    try:
        plan = json.loads(m.group()) if m else []
    except json.JSONDecodeError:
        plan = []
    return [p for p in plan if isinstance(p, dict) and p.get("direction") in W.DIRS][:MAX_MOVES]


def _intended(pos: tuple[int, int], plan: list[dict]) -> list[tuple[int, int]]:
    """Where the plan says the robot will walk, ignoring walls: the plan's picture of the world."""
    out, (r, c) = [], pos
    for p in plan:
        dr, dc = W.DIRS[p["direction"]]
        for _ in range(max(1, min(int(p.get("steps", 1) or 1), 10))):
            r, c = r + dr, c + dc
            out.append((r, c))
    return out


async def react(brain: Brain, world: W.GridWorld, lessons: list[str] | None = None) -> Trajectory:
    system = REACT + ("\n\nLessons from your previous attempts at this level:\n- " + "\n- ".join(lessons) if lessons else "")
    agent = TinyAgent(brain, world.tools(), system, max_turns=MAX_MOVES, done=lambda: world.reached, max_tokens=2048)
    return await agent.run("Reach the goal G.\n\n" + world.describe())


async def planner(brain: Brain, world: W.GridWorld, replan: bool,
                  lessons: list[str] | None = None) -> tuple[Trajectory, list[dict]]:
    traj = Trajectory(task="plan" + (" + replan" if replan else " then execute"))
    plans, history = [], []
    moves_left, turn = MAX_MOVES, 0
    while moves_left > 0 and not world.reached and len(plans) < 10:
        turn += 1
        ctx = world.describe() + ("\n\nWhat happened so far:\n" + "\n".join(history[-12:]) if history else "")
        system = PLAN + ("\n\nLessons from your previous attempts at this level:\n- " + "\n- ".join(lessons)
                         if lessons else "")
        r = await brain.ask(ctx, system, max_tokens=1024)
        traj.prompt_tokens += r.prompt_tokens
        traj.completion_tokens += r.completion_tokens
        plan = _parse_plan(r.content)
        plans.append({"turn": turn, "at": world.pos, "plan": plan, "frame": len(world.frames) - 1})
        traj.steps.append(Step("say", "plan: " + json.dumps(plan), turn=turn))
        if not plan:
            break
        surprised = False
        for p in plan:
            if moves_left <= 0 or world.reached:
                break
            moves_left -= 1
            traj.tool_calls += 1
            res = world.move(p["direction"], int(p.get("steps", 1) or 1)).split("\n\n")[0]
            traj.steps.append(Step("act", tool="move", args=p, turn=turn))
            traj.steps.append(Step("observe", res, tool="move", turn=turn))
            history.append(f"move {p['direction']} {p.get('steps', 1)}: {res}")
            if replan and ("bumped" in res or "locked" in res):
                surprised = True
                break
        if not replan or world.reached:
            break
        if not surprised:
            history.append("(the plan ran out)")
    traj.turns = turn
    traj.stopped = "done" if world.reached else ("plan ran out" if not replan else "budget")
    return traj, plans


async def episode(brain: Brain, level: str, strategy: str, seed: int) -> dict:
    out = {"level": level, "strategy": strategy, "seed": seed}
    if strategy == "Reflexion":
        lessons, attempts = [], []
        for k in range(3):
            world = W.GridWorld(level, fog=True)
            traj, plans = await react(brain, world, lessons), []
            attempts.append({"reached": world.reached, "moves": world.moves, "bumps": world.bumps,
                             "frames": [{"pos": list(f.pos), "grid": f.grid, "keys": f.keys, "event": f.event} for f in world.frames],
                             "tokens": traj.completion_tokens, "traj": json.loads(traj.to_json()), "plans": plans})
            if world.reached:
                break
            log = "\n".join(f"move {s.args}" if s.kind == "act" else f"  -> {s.text.splitlines()[0]}"
                            for s in traj.steps if s.kind in ("act", "observe"))[-3000:]
            r = await brain.ask(REFLECT.format(log=log, map=world.explored()), max_tokens=300)
            lessons.append(r.content.strip())
        last = attempts[-1]
        out.update(reached=last["reached"], attempts=attempts, lessons=lessons, moves=last["moves"],
                   bumps=last["bumps"], frames=last["frames"], tokens=sum(a["tokens"] for a in attempts),
                   llm_calls=sum(a["traj"]["turns"] for a in attempts) + len(lessons), traj=last["traj"],
                   plans=last["plans"])
        return out
    world = W.GridWorld(level, fog=True)
    plans = []
    if strategy == "ReAct":
        traj = await react(brain, world)
        calls = traj.turns
    else:
        traj, plans = await planner(brain, world, replan=strategy == "plan + replan")
        calls = len(plans)
    out.update(reached=world.reached, moves=world.moves, bumps=world.bumps, plans=plans, llm_calls=calls,
               frames=[{"pos": list(f.pos), "grid": f.grid, "keys": f.keys, "event": f.event} for f in world.frames],
               tokens=traj.completion_tokens, traj=json.loads(traj.to_json()))
    return out


def plan_replay(ep: dict, title: str) -> str:
    """Each plan drawn on the world it was made in (amber dots = where it intended to walk),
    next to where the robot actually ended up before the next plan."""
    frames, pages, caps = ep["frames"], [], []
    plans = ep.get("plans") or []
    for i, p in enumerate(plans):
        f0 = frames[p["frame"]]
        end = plans[i + 1]["frame"] if i + 1 < len(plans) else len(frames) - 1
        f1 = frames[end]
        trail = [tuple(x["pos"]) for x in frames[p["frame"]:end + 1]]
        made = W.svg(W.Frame(tuple(f0["pos"]), f0["grid"], f0["keys"]), fog=True,
                     plan=_intended(tuple(p["at"]), p["plan"]))
        went = W.svg(W.Frame(tuple(f1["pos"]), f1["grid"], f1["keys"]), trail, fog=True)
        steps = ", ".join(f"{x['direction']} {x.get('steps', 1)}" for x in p["plan"])
        pages.append(R.row(f'<div><div style="font-size:12px;color:{R.YELLOW}">plan {i + 1}: what it saw, and where it meant to go</div>{made}</div>',
                           f'<div><div style="font-size:12px;color:{R.BLUE}">what actually happened</div>{went}</div>',
                           f'<div style="max-width:320px;font-size:12px;font-family:ui-monospace,monospace;color:{R.INK2}">'
                           f'{R.esc(steps)}<br><br>{R.esc(f1["event"])}</div>'))
        caps.append(f"plan {i + 1} of {len(plans)}: {len(p['plan'])} moves planned from row {p['at'][0]}, col {p['at'][1]}")
    return R.slider(pages, caps, title=title, interval_ms=1600) if pages else ""


async def main(argv: list[str] | None = None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default=",".join(LEVELS))
    ap.add_argument("--repeats", type=int, default=4)
    a = ap.parse_args(argv or [])
    levels = a.levels.split(",")
    brain = Brain(concurrency=24)
    head = [R.intro(
        "Planning is deciding several actions before taking them; reflection is looking back at what happened and "
        "changing course. Both matter most when the agent cannot see everything: here the robot sees only a 5x5 "
        f"window, so the keys, doors and goal start out hidden. {len(STRATEGIES)} strategies × {len(levels)} levels × "
        f"{a.repeats} runs, each with a budget of {MAX_MOVES} moves per attempt.")]
    jobs = [(lv, s, k) for lv in levels for s in STRATEGIES for k in range(a.repeats)]
    done = []

    async def one(j):
        ep = await episode(brain, *j)
        done.append(ep)
        R.live(*head, R.progress(f"{len(done)} of {len(jobs)} episodes", len(done) / len(jobs)))
        return ep
    eps = await gather_limited([one(j) for j in jobs], limit=16)

    parts = list(head)
    for lv in levels:
        f = W.GridWorld(lv).frames[0]
        parts.append(f'<div style="display:inline-block;margin:0 12px 6px 0"><div style="font-size:12px;color:{R.INK2}">'
                     f'{lv}: the whole map (shortest route {W.optimal_steps(lv)} moves)</div>{W.svg(f)}</div>')
    parts.append(R.explain(how="The maps as they really are. The robot never sees them like this: it starts with "
                               "the 5x5 corner around 🤖 and has to find out the rest."))

    # scoreboard
    parts.append(R.h3("Who reached the goal"))
    succ = {s: statistics.mean(e["reached"] for e in eps if e["strategy"] == s) for s in STRATEGIES}
    grid = [[statistics.mean(e["reached"] for e in eps if e["strategy"] == s and e["level"] == lv) for lv in levels]
            for s in STRATEGIES]
    stat = {s: {"calls": statistics.mean(e["llm_calls"] for e in eps if e["strategy"] == s),
                "tokens": statistics.mean(e["tokens"] for e in eps if e["strategy"] == s),
                "bumps": statistics.mean(e["bumps"] for e in eps if e["strategy"] == s)} for s in STRATEGIES}
    parts.append(R.row(
        R.heatmap(STRATEGIES, levels, grid, title=f"success rate ({a.repeats} runs per cell)"),
        R.table(["strategy", "reached goal", "LLM calls", "tokens out", "bumps"],
                [[s, R.pct(succ[s]), f"{stat[s]['calls']:.1f}", f"{stat[s]['tokens']:,.0f}", f"{stat[s]['bumps']:.1f}"]
                 for s in STRATEGIES], caption="per episode; Reflexion counts all its attempts and lessons")))

    # Reflexion over attempts
    refl = [e for e in eps if e["strategy"] == "Reflexion"]
    by_attempt = [statistics.mean(any(x["reached"] for x in e["attempts"][:k + 1]) for e in refl) for k in range(3)]
    parts.append(R.h3("Agents that improve: Reflexion, attempt by attempt"))
    parts.append(R.row(
        R.line_chart({"Reflexion": [(k + 1, v) for k, v in enumerate(by_attempt)],
                      "ReAct (one attempt)": [(1, succ["ReAct"]), (3, succ["ReAct"])]},
                     "share of episodes solved by attempt k", "attempt", "solved", ylim=(0, 1), markers=True,
                     colors={"Reflexion": R.GREEN, "ReAct (one attempt)": R.BLUE}, width=460),
        R.intro("<b>Lessons it wrote itself</b> (one episode, in order):<br>" + "<br><br>".join(
            f"<span style='color:{R.GREEN}'>after attempt {i + 1}:</span> {R.esc(t)}"
            for i, t in enumerate(next((e["lessons"] for e in refl if e["lessons"]), []))) or "(every episode solved on attempt 1)")))

    # plans vs reality
    parts.append(R.h3("Plans meet the fog"))
    for s in ("plan-then-execute", "plan + replan"):
        cands = [e for e in eps if e["strategy"] == s and e["level"] == levels[-1] and e.get("plans")]
        if cands:
            e = max(cands, key=lambda e: (len(e["plans"]), e["reached"]))
            parts.append(plan_replay(e, f"{s} on {e['level']}: {len(e['plans'])} plan(s), "
                                        f"{'reached the goal' if e['reached'] else 'did not reach the goal'}"))
    parts.append(R.explain(how="Left: the window it planned from, with amber dots where the plan meant to walk "
                               "(walls ignored: that is the plan's own picture of the world). Middle: where it "
                               "actually ended up. Plans drawn into '?' cells are guesses."))
    best = max(STRATEGIES, key=lambda s: succ[s])
    n = len([e for e in eps if e["strategy"] == best])
    se = R.se_prop(0.5, n)
    parts.append(R.takeaways([
        f"Success: " + ", ".join(f"{s} {R.pct(succ[s])}" for s in STRATEGIES) + f" ({n} runs each).",
        (f"Plan-then-execute vs plan + replan: {R.gap_words(succ['plan + replan'], succ['plan-then-execute'], se * 1.41)}. "
         "A plan made in the fog is a hypothesis; replanning on surprise is what turns it into a strategy."
         if max(succ["plan + replan"], succ["plan-then-execute"]) > 0 else
         f"Both planners failed every run. A route guessed through cells it has never seen runs into walls (the "
         f"replans show it), and even replanning on every surprise ran out of the {MAX_MOVES}-move budget: in the "
         "fog, deciding one move at a time with fresh eyes beat committing to a route."),
        f"ReAct re-decides every move ({stat['ReAct']['calls']:.1f} LLM calls per episode) where plan + replan used "
        f"{stat['plan + replan']['calls']:.1f}: planning trades reactivity for fewer, bigger decisions.",
        f"Reflexion (ReAct allowed three attempts, with lessons in between) solved {R.pct(by_attempt[0])} on the first attempt "
        f"and {R.pct(by_attempt[-1])} within three. (Its first attempt is plain ReAct, so any gap between that and the "
        f"ReAct row, {R.pct(succ['ReAct'])}, is run-to-run noise.) "
        + ("Nothing about the model changed between attempts: what improved was the lessons it wrote about its own "
           "failures and read back before trying again." if by_attempt[-1] > by_attempt[0] else
           "The retries did not help this time: the episodes that failed once failed again, lessons and all. The "
           "lessons read well (they name walls, keys and doors by row and column), but a correct lesson about where "
           "things are is not the same as a route the model can then follow."),
    ]))
    for s in STRATEGIES:
        e = next((x for x in eps if x["strategy"] == s and x["level"] == levels[-1]), None)
        if e:
            parts.append(R.trajectory(Trajectory.from_json(json.dumps(e["traj"])), f"{s} on {e['level']}", open_=False))
    parts.append(R.details("Brain usage", R.text(json.dumps(brain.usage(), indent=1))))
    return parts


if __name__ == "__main__":
    import pathlib
    import sys
    out = asyncio.run(main(sys.argv[1:]))
    pathlib.Path("ch06_smoke.html").write_text(R.STYLE + "".join(out))
    print("wrote ch06_smoke.html")
