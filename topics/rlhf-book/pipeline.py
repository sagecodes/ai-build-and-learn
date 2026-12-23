"""Flyte entry points: run any chapter's project on the devbox.

    # One chapter, by its own task (the run is named after it). Extra script flags go
    # through `args`.
    flyte run pipeline.py ch04_sft
    flyte run pipeline.py ch04_sft --args "--sizes ''"

    # Every chapter, one after the other (one GPU), one report with a tab per chapter.
    flyte run pipeline.py book

Each chapter stays a plain `python -m chNN_x.module` program; this file runs its `main()`,
which returns the report's HTML parts, and adds what it printed.
"""

from __future__ import annotations

import contextlib
import html
import io
import logging
import tempfile
from pathlib import Path

import flyte
import flyte.report
from flyte.io import File

# Every chapter module is imported at top level so `flyte run` bundles it into the
# task's code (a lazy import inside the task dies with ModuleNotFoundError in the pod).
from ch04_sft import sft
from ch05_reward_model import rm
from ch06_policy_gradient import pg
from ch07_rlvr import rlvr
from ch08_dpo import dpo
from ch09_rejection_sampling import rejection
from ch12_distillation import distill
from ch13_tool_use import tools
from ch14_overoptimization import overopt
from ch15_regularization import kl
from ch16_evaluation import evaluation
import report as R
from config import gpu_env, orch_env

logging.basicConfig(level=logging.WARNING, format="%(message)s", force=True)
for _name in ("lm", "report", "rl", __name__, *[m.__name__ for m in (sft, rm, pg, rlvr, dpo, rejection, distill,
                                                                     tools, overopt, kl, evaluation)]):
    logging.getLogger(_name).setLevel(logging.INFO)
log = logging.getLogger(__name__)

CHAPTERS = {
    4: ("Instruction fine-tuning: teaching a base model to take turns", sft),
    5: ("Reward modeling: Bradley-Terry, outcome vs process, LLM-as-a-judge", rm),
    6: ("Reinforcement learning: REINFORCE, RLOO, GRPO and PPO against a reward model", pg),
    7: ("Reasoning: RL with verifiable rewards on grade-school maths", rlvr),
    8: ("Direct preference optimization: DPO, the beta dial, offline vs online", dpo),
    9: ("Rejection sampling and best-of-N", rejection),
    12: ("Synthetic data: off-policy vs on-policy distillation", distill),
    13: ("Tool use: a calculator the model learns to call", tools),
    14: ("Over-optimization: proxy reward up, gold reward down", overopt),
    15: ("Regularization: the KL penalty as a dial", kl),
    16: ("Evaluation: how the prompt and the parser move the score", evaluation),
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
    """Run one chapter inside the current task. Returns its report section as an HTML
    file (a File, not a str: sections with replays are megabytes)."""
    import shlex
    title, module = CHAPTERS[number]
    R.set_live_title(f"<h2>Chapter {number}: {html.escape(title)}</h2>")
    R.live(R.progress("starting: loading models and data", 0.0))
    tee = _Tee()
    with contextlib.redirect_stdout(tee):
        # Run in this thread, not asyncio.to_thread: the chapters repaint the report from
        # inside their training loops, and flyte's sync report API wants this thread.
        parts = module.main(shlex.split(args))
    section = "".join(parts) + R.details("Raw console output", R.text(tee.buf.getvalue()))
    await flyte.report.replace.aio(R.STYLE + section)
    await flyte.report.flush.aio()
    path = Path(tempfile.mkdtemp(prefix=f"ch{number:02d}-")) / "section.html"
    path.write_text(section)
    return await File.from_local(str(path))


@gpu_env.task(report=True)
async def ch04_sft(args: str = "") -> File:
    return await _run_chapter(4, args)


@gpu_env.task(report=True)
async def ch05_reward_model(args: str = "") -> File:
    return await _run_chapter(5, args)


@gpu_env.task(report=True)
async def ch06_policy_gradient(args: str = "") -> File:
    return await _run_chapter(6, args)


@gpu_env.task(report=True)
async def ch07_rlvr(args: str = "") -> File:
    return await _run_chapter(7, args)


@gpu_env.task(report=True)
async def ch08_dpo(args: str = "") -> File:
    return await _run_chapter(8, args)


@gpu_env.task(report=True)
async def ch09_rejection_sampling(args: str = "") -> File:
    return await _run_chapter(9, args)


@gpu_env.task(report=True)
async def ch12_distillation(args: str = "") -> File:
    return await _run_chapter(12, args)


@gpu_env.task(report=True)
async def ch13_tool_use(args: str = "") -> File:
    return await _run_chapter(13, args)


@gpu_env.task(report=True)
async def ch14_overoptimization(args: str = "") -> File:
    return await _run_chapter(14, args)


@gpu_env.task(report=True)
async def ch15_regularization(args: str = "") -> File:
    return await _run_chapter(15, args)


@gpu_env.task(report=True)
async def ch16_evaluation(args: str = "") -> File:
    return await _run_chapter(16, args)


TASKS = {4: ch04_sft, 5: ch05_reward_model, 6: ch06_policy_gradient, 7: ch07_rlvr, 8: ch08_dpo,
         9: ch09_rejection_sampling, 12: ch12_distillation, 13: ch13_tool_use, 14: ch14_overoptimization,
         15: ch15_regularization, 16: ch16_evaluation}


@orch_env.task(report=True)
async def book(chapters: list[int] | None = None) -> str:
    """Every chapter, one at a time (there is one GPU), one tab per chapter."""
    numbers = chapters or sorted(CHAPTERS)
    done = []
    for n in numbers:
        await flyte.report.replace.aio(R.STYLE + f"<h2>RLHF book</h2><p>Running chapter {n} "
                                       f"({len(done)} of {len(numbers)} done)...</p>")
        await flyte.report.flush.aio()
        f = await TASKS[n]()
        flyte.report.get_tab(f"Chapter {n}").replace(R.STYLE + Path(await f.download()).read_text())
        done.append(n)
    index = "".join(f"<li>Chapter {n}: {html.escape(CHAPTERS[n][0])}</li>" for n in numbers)
    await flyte.report.replace.aio(R.STYLE + f"<h2>RLHF book: chapter projects</h2><ul>{index}</ul>")
    await flyte.report.flush.aio()
    return f"ran chapters {numbers}"
