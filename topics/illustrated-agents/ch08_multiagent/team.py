"""Chapter 8: multi-agent systems, a supervisor and its research workers.

A deep-research question that splits naturally ("which of these three bridges has the
longest main span?") is answered two ways, with the same Wikipedia tools:

  single agent   one TinyAgent researches everything itself, one step after another
  team           a supervisor splits the question into one sub-question per thing being
                 compared, hands each to a worker agent (its own Flyte action, so they run
                 at the same time in separate pods), then writes the answer from their reports

Compared on correctness, wall-clock time, tokens and tool calls, with a timeline showing the
workers running side by side.

    python -m ch08_multiagent.team --questions 3
    flyte run pipeline.py ch08_multiagent
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time

import report as R
from brain import Brain
from config import worker_env
from tinyagent import TinyAgent, Trajectory, gather_limited, tool

UA = {"User-Agent": "illustrated-agents-bookclub/0.1 (learning project; https://github.com/)"}
API = "https://en.wikipedia.org/w/api.php"

QUESTIONS = [
    ("Which was founded first: the University of Oxford, the University of Bologna, or the University of Paris? "
     "Give the founding year of each.", [["bologna"], ["1088"]]),
    ("Which of these bridges has the longest main span: the Golden Gate Bridge, the Akashi Kaikyo Bridge, or the "
     "Humber Bridge? Give each main span in metres.", [["akashi"], ["1991", "1,991"]]),
    ("Of Mount Everest, K2 and Kangchenjunga, which was first climbed earliest, and in what year?",
     [["everest"], ["1953"]]),
    ("Which programming language was released first: Python, Java, Ruby or JavaScript? Give each one's first "
     "release year.", [["python"], ["1991"]]),
    ("Which is the highest: Kilimanjaro, Mount Elbrus, or Aconcagua? Give each height in metres.",
     [["aconcagua"], ["6,96", "696"]]),  # 6,961 m in older surveys, 6,967 m on Wikipedia now
    ("Which space telescope launched first: Hubble, Spitzer, or the James Webb Space Telescope? Give each launch year.",
     [["hubble"], ["1990"]]),
    ("Which lake is deepest: Lake Baikal, Lake Tanganyika, or Crater Lake? Give each maximum depth in metres.",
     [["baikal"], ["1642", "1,642"]]),
    ("Which of these won Nobel Prizes in two different fields: Marie Curie, Linus Pauling, Frederick Sanger?",
     [["curie"], ["pauling"]]),
]

RESEARCH = ("You are a research agent. Use Wikipedia (wiki_search, then wiki_read) to find the facts asked for. "
            "Quote exact figures from the article. Finish with a short report of what you found.")
SUPERVISE = ("You lead a research team. Split this question into independent sub-questions, one per item being "
             "compared, each answerable on its own by a researcher with Wikipedia. Reply with a JSON list of strings "
             "only.\n\nQuestion: {q}")
SYNTH = ("Answer the question using your researchers' reports. Give the figures, then the answer in one sentence."
         "\n\nQuestion: {q}\n\nReports:\n{reports}")


def wiki_tools() -> list:
    import httpx

    @tool
    def wiki_search(query: str) -> str:
        """Search English Wikipedia; returns the top article titles with a snippet.

        Args:
            query: search words
        """
        r = httpx.get(API, params={"action": "query", "list": "search", "srsearch": query, "format": "json",
                                   "srlimit": 5}, headers=UA, timeout=30)
        hits = r.json().get("query", {}).get("search", [])
        return "\n".join(f"{h['title']}: {re.sub('<[^>]+>', '', h['snippet'])}" for h in hits) or "no results"

    @tool
    def wiki_read(title: str, find: str = "") -> str:
        """Read a Wikipedia article as plain text (the first 4,000 characters, or the passages around `find`).

        Args:
            title: exact article title from wiki_search
            find: optional word or phrase to jump to (e.g. "main span", "founded")
        """
        r = httpx.get(API, params={"action": "query", "prop": "extracts", "explaintext": 1, "titles": title,
                                   "format": "json", "redirects": 1}, headers=UA, timeout=30)
        pages = r.json().get("query", {}).get("pages", {})
        text = next(iter(pages.values()), {}).get("extract", "") if pages else ""
        if not text:
            return f"no article titled {title!r}; use wiki_search to find the exact title"
        if find:
            idx = [m.start() for m in re.finditer(re.escape(find), text, re.I)][:4]
            if idx:
                return "\n...\n".join(text[max(0, i - 500):i + 700] for i in idx)
            return f"'{find}' not found in {title}. Start of article:\n" + text[:2000]
        return text[:4000] + (f"\n[... {len(text) - 4000} more characters; use find= to jump]" if len(text) > 4000 else "")

    return [wiki_search, wiki_read]


@worker_env.task
async def researcher(subquestion: str) -> str:
    """One worker agent, one sub-question, its own pod."""
    t0 = time.time()
    agent = TinyAgent(Brain(concurrency=2), wiki_tools(), RESEARCH, max_turns=8, max_tokens=2048)
    traj = await agent.run(subquestion)
    return json.dumps({"q": subquestion, "report": traj.answer, "seconds": time.time() - t0,
                       "tokens": traj.completion_tokens, "calls": traj.tool_calls, "traj": json.loads(traj.to_json())})


def grade(answer: str, keys: list[list[str]]) -> bool:
    a = answer.lower().replace(" ", "").replace(" ", "")
    return all(any(k.replace(" ", "") in a for k in group) for group in keys)


async def team(brain: Brain, q: str) -> dict:
    t0 = time.time()
    plan = await brain.ask(SUPERVISE.format(q=q), max_tokens=400, temperature=0.0)
    try:
        subs = [str(s) for s in json.loads(re.search(r"\[.*\]", plan.content, re.S).group())][:5]
    except (AttributeError, json.JSONDecodeError):
        subs = [q]
    t_plan = time.time() - t0
    spans = []

    async def one(s):
        a = time.time() - t0
        r = json.loads(await researcher(s))
        spans.append((s, a, time.time() - t0))
        return r
    reports = await asyncio.gather(*(one(s) for s in subs))
    t_work = time.time() - t0
    syn = await brain.ask(SYNTH.format(q=q, reports="\n\n".join(f"[{r['q']}]\n{r['report']}" for r in reports)),
                          max_tokens=600, temperature=0.0)
    total = time.time() - t0
    return {"answer": syn.content, "subs": subs, "reports": reports, "seconds": total,
            "timeline": {"plan": (0, t_plan), "workers": spans, "synth": (t_work, total)},
            "tokens": plan.completion_tokens + syn.completion_tokens + sum(r["tokens"] for r in reports),
            "calls": sum(r["calls"] for r in reports),
            "worker_seconds": sum(r["seconds"] for r in reports)}


async def single(brain: Brain, q: str) -> dict:
    t0 = time.time()
    agent = TinyAgent(brain, wiki_tools(), RESEARCH, max_turns=20, max_tokens=2048)
    traj = await agent.run(q)
    return {"answer": traj.answer, "seconds": time.time() - t0, "tokens": traj.completion_tokens,
            "calls": traj.tool_calls, "traj": json.loads(traj.to_json())}


async def main(argv: list[str] | None = None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=int, default=len(QUESTIONS))
    a = ap.parse_args(argv or [])
    qs = QUESTIONS[:a.questions]
    brain = Brain(concurrency=16)
    head = [R.intro(
        "One agent with a long to-do list works through it in order. A <b>multi-agent system</b> splits the work: a "
        "supervisor plans, workers each take one piece, and the supervisor puts their findings together. Here both "
        f"designs answer the same {len(qs)} comparison questions from Wikipedia, with the same tools. Each worker is "
        "its own Flyte action, so the team's research really runs in parallel, in separate pods.")]
    R.live(*head, R.progress("single agent on every question", 0.05))
    singles = await gather_limited([single(brain, q) for q, _ in qs], limit=8)
    teams = []
    for i, (q, _) in enumerate(qs):  # one question at a time: the timelines stay clean
        R.live(*head, R.progress(f"team on question {i + 1} of {len(qs)}", 0.3 + 0.7 * i / len(qs)))
        teams.append(await team(brain, q))

    parts = list(head)
    acc_s = [grade(s["answer"], k) for s, (_, k) in zip(singles, qs)]
    acc_t = [grade(t["answer"], k) for t, (_, k) in zip(teams, qs)]
    stat = lambda xs, f: statistics.mean(f(x) for x in xs)  # noqa: E731
    parts.append(R.tiles([
        ("single agent: right", f"{sum(acc_s)}/{len(qs)}", f"{stat(singles, lambda x: x['seconds']):.0f}s per question"),
        ("team: right", f"{sum(acc_t)}/{len(qs)}", f"{stat(teams, lambda x: x['seconds']):.0f}s per question (wall clock)"),
        ("team: worker-seconds", f"{stat(teams, lambda x: x['worker_seconds']):.0f}s", "summed over workers, per question"),
        ("tokens out per question", f"{stat(singles, lambda x: x['tokens']):,.0f} vs {stat(teams, lambda x: x['tokens']):,.0f}", "single vs team"),
    ]))

    # one question's timeline
    pick = max(range(len(qs)), key=lambda i: len(teams[i]["subs"]))
    tl = teams[pick]["timeline"]
    bars_ = [("supervisor: plan", *tl["plan"], R.VIOLET)]
    bars_ += [(f"worker: {s[:60]}", a_, b, R.AQUA) for s, a_, b in sorted(tl["workers"], key=lambda x: x[1])]
    bars_ += [("supervisor: write answer", *tl["synth"], R.VIOLET), ("single agent (same question)", 0, singles[pick]["seconds"], R.BLUE)]
    parts.append(R.h3("Orchestration: one question, as it ran"))
    parts.append(R.intro(f"<b>{R.esc(qs[pick][0])}</b>"))
    parts.append(R.gantt(bars_, "seconds since the question arrived"))
    parts.append(R.explain(how="Each worker bar is a separate Flyte action (its own pod, which includes a few seconds "
                               "of pod start-up). The blue bar is the single agent doing all of it alone.",
                           notice=f"The supervisor split this into {len(teams[pick]['subs'])} sub-questions. The workers "
                                  f"ran side by side; the slowest one set the pace. Wall clock: team "
                                  f"{teams[pick]['seconds']:.0f}s vs single agent {singles[pick]['seconds']:.0f}s."))
    cols = []
    for r in teams[pick]["reports"]:
        cols.append('<div style="flex:1;min-width:260px">' + R.chat_card(r["q"], r["report"][:900],
                    meta=f"{r['calls']} tool calls · {r['tokens']} tokens · {r['seconds']:.0f}s") + "</div>")
    parts.append(R.row(*cols))
    parts.append(R.chat_card("supervisor's answer", teams[pick]["answer"][:1500]))

    # every question
    parts.append(R.h3("Every question"))
    rows = []
    for i, (q, _) in enumerate(qs):
        rows.append([R.esc(q[:70] + "…"), "✓" if acc_s[i] else "✗", f"{singles[i]['seconds']:.0f}s",
                     f"{singles[i]['calls']}", "✓" if acc_t[i] else "✗", f"{teams[i]['seconds']:.0f}s",
                     f"{len(teams[i]['subs'])}", f"{teams[i]['calls']}"])
    parts.append(R.table(["question", "single", "time", "calls", "team", "time", "workers", "calls"], rows))
    speed = stat(singles, lambda x: x["seconds"]) / max(1e-9, stat(teams, lambda x: x["seconds"]))
    tok_ratio = stat(teams, lambda x: x["tokens"]) / max(1, stat(singles, lambda x: x["tokens"]))
    parts.append(R.takeaways([
        f"Correct: single agent {sum(acc_s)}/{len(qs)}, team {sum(acc_t)}/{len(qs)}.",
        f"Wall clock: the team took {1 / speed:.2f}x the single agent's time per question "
        f"({'faster' if speed > 1 else 'slower'}): parallel workers cut the research time, but every hand-off "
        "(planning, pod start-up, writing up) adds its own.",
        f"Tokens: the team spent {tok_ratio:.2f}x the single agent's completion tokens. Splitting work means each worker "
        "re-reads its own context, and the supervisor reads every report.",
        "The design question is not 'one agent or many' but where the seams go: work that splits cleanly into "
        "independent pieces (one per thing being compared) is what a team is good at.",
    ]))
    for i in range(min(2, len(qs))):
        parts.append(R.trajectory(Trajectory.from_json(json.dumps(singles[i]["traj"])), f"single agent: question {i + 1}", open_=False))
    parts.append(R.details("Brain usage (chapter task only; workers have their own)", R.text(json.dumps(brain.usage(), indent=1))))
    return parts


if __name__ == "__main__":
    import pathlib
    import sys
    out = asyncio.run(main(sys.argv[1:]))
    pathlib.Path("ch08_smoke.html").write_text(R.STYLE + "".join(out))
    print("wrote ch08_smoke.html")
