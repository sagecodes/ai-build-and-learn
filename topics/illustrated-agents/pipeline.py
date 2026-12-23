"""Flyte entry points: run any chapter's project on the devbox.

    flyte run pipeline.py ch01_tinyagent                       # one chapter; the run is named after it
    flyte run pipeline.py ch03_reasoning --args "--problems 40"  # with script flags
    flyte run pipeline.py illustrated_agents_book             # every chapter in turn, a tab each

Each chapter stays a plain `python -m chNN_x.module` program whose `main()` returns the
report's HTML parts; this file runs it inside a task and adds what it printed. Every agent
chapter needs the Qwen4 vLLM app from ../qwen4/serve to be up.
"""

from __future__ import annotations

import contextlib
import html
import inspect
import io
import logging
import tempfile
from pathlib import Path

import flyte
import flyte.report
from flyte.io import File

# Every chapter module is imported at top level so `flyte run` bundles it into the task's
# code (a lazy import inside a task dies with ModuleNotFoundError in the pod).
from ch01_tinyagent import loop
from ch02_llm import inside
from ch03_reasoning import test_time
from ch04_memory import memory
from ch05_tools import tools
from ch06_planning import planning
from ch07_evals import evals
from ch08_multiagent import team
from ch09_multimodal import vision
from ch10_code import code_agent
import report as R
from config import chapter_env, orch_env, torch_env

logging.basicConfig(level=logging.WARNING, format="%(message)s", force=True)
_MODULES = (loop, inside, test_time, memory, tools, planning, evals, team, vision, code_agent)
for _name in ("report", "tinyagent", "brain", __name__, *[m.__name__ for m in _MODULES]):
    logging.getLogger(_name).setLevel(logging.INFO)
log = logging.getLogger(__name__)

CHAPTERS = {
    1: ("Introduction: TinyAgent, an LLM in a perceive-decide-act loop", loop),
    2: ("Large language models: the brain, opened up", inside),
    3: ("Reasoning LLMs: buying accuracy with test-time compute", test_time),
    4: ("Memory: what the agent forgets", memory),
    5: ("Tool usage, tool learning, and the Model Context Protocol", tools),
    6: ("Planning and reflection, in the dark", planning),
    7: ("Evaluating agents: outcome, trajectory, reliability, safety", evals),
    8: ("Multi-agent systems: a supervisor and its research workers", team),
    9: ("Multi-modal understanding: TinyAgent with eyes", vision),
    10: ("Code agents: write, run, read the error, fix", code_agent),
}


class _Tee(io.TextIOBase):
    """Print to the pod log AND keep a copy for the report's console section."""

    def __init__(self):
        self.buf = io.StringIO()

    def write(self, s):
        self.buf.write(s)
        if s.strip():
            log.info(s.rstrip())
        return len(s)


async def _run_chapter(number: int, args: str) -> File:
    """Run one chapter inside the current task. Returns its report section as an HTML file
    (a File, not a str: sections with replays are megabytes)."""
    import shlex
    title, module = CHAPTERS[number]
    R.set_live_title(f"<h2>Chapter {number}: {html.escape(title)}</h2>")
    R.live(R.progress("starting", 0.0))
    tee = _Tee()
    with contextlib.redirect_stdout(tee):
        out = module.main(shlex.split(args))
        parts = await out if inspect.isawaitable(out) else out
    section = "".join(parts) + R.details("Raw console output", R.text(tee.buf.getvalue()))
    await flyte.report.replace.aio(R.STYLE + R._live_title + section)
    await flyte.report.flush.aio()
    path = Path(tempfile.mkdtemp(prefix=f"ch{number:02d}-")) / "section.html"
    path.write_text(section)
    return await File.from_local(str(path))


@chapter_env.task(report=True)
async def ch01_tinyagent(args: str = "") -> File:
    return await _run_chapter(1, args)


@torch_env.task(report=True)
async def ch02_llm(args: str = "") -> File:
    return await _run_chapter(2, args)


@chapter_env.task(report=True)
async def ch03_reasoning(args: str = "") -> File:
    return await _run_chapter(3, args)


@chapter_env.task(report=True)
async def ch04_memory(args: str = "") -> File:
    return await _run_chapter(4, args)


@chapter_env.task(report=True)
async def ch05_tools(args: str = "") -> File:
    return await _run_chapter(5, args)


@chapter_env.task(report=True)
async def ch06_planning(args: str = "") -> File:
    return await _run_chapter(6, args)


@chapter_env.task(report=True)
async def ch07_evals(args: str = "") -> File:
    return await _run_chapter(7, args)


@chapter_env.task(report=True)
async def ch08_multiagent(args: str = "") -> File:
    return await _run_chapter(8, args)


@torch_env.task(report=True)
async def ch09_multimodal(args: str = "") -> File:
    return await _run_chapter(9, args)


@chapter_env.task(report=True)
async def ch10_code(args: str = "") -> File:
    return await _run_chapter(10, args)


TASKS = {1: ch01_tinyagent, 2: ch02_llm, 3: ch03_reasoning, 4: ch04_memory, 5: ch05_tools, 6: ch06_planning,
         7: ch07_evals, 8: ch08_multiagent, 9: ch09_multimodal, 10: ch10_code}


@orch_env.task(report=True)
async def illustrated_agents_book(chapters: list[int] | None = None) -> str:
    """Every chapter, one at a time (they share one vLLM server), one tab per chapter."""
    numbers = chapters or sorted(CHAPTERS)
    done, failed = [], []
    for n in numbers:
        await flyte.report.replace.aio(R.STYLE + f"<h2>An Illustrated Guide to AI Agents</h2><p>Running chapter {n} "
                                       f"({len(done)} of {len(numbers)} done)...</p>")
        await flyte.report.flush.aio()
        try:
            f = await TASKS[n]()
            flyte.report.get_tab(f"Chapter {n}").replace(R.STYLE + Path(await f.download()).read_text())
            done.append(n)
        except Exception as e:  # one broken chapter must not cost the rest of the book
            log.exception("chapter %d failed", n)
            failed.append(n)
            flyte.report.get_tab(f"Chapter {n}").replace(
                R.STYLE + f"<h2>Chapter {n}: {html.escape(CHAPTERS[n][0])}</h2>"
                f"<p>This chapter failed; the others ran. Its own action in this run has the log.</p>"
                + R.text(f"{type(e).__name__}: {e}"[:4000]))
    index = "".join(f"<li>Chapter {n}: {html.escape(CHAPTERS[n][0])}{' (failed)' if n in failed else ''}</li>"
                    for n in numbers)
    await flyte.report.replace.aio(R.STYLE + f"<h2>An Illustrated Guide to AI Agents: chapter projects</h2>"
                                   f"<ul>{index}</ul>")
    await flyte.report.flush.aio()
    return f"ran chapters {done}" + (f", failed {failed}" if failed else "")
