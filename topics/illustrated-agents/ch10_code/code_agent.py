"""Chapter 10: code agents. Write, run, read the error, fix.

HumanEval: 164 Python functions, each with a docstring and hidden unit tests. Two ways to
solve them with the same model:

  one shot     write the function once; nothing is run
  code agent   a run_python tool: it can execute its draft (and any tests it writes for itself,
               the docstring examples run automatically), read the output, and fix it; up to
               five rounds, then `submit`

Both are graded on the hidden tests, which the agent never sees. Model-written code never
runs in the chapter's pod: the problems are split into shards, and each shard is a Flyte
action (a sandbox pod) where every execution is a subprocess with a timeout.

    python -m ch10_code.code_agent --problems 12 --shards 2
    flyte run pipeline.py ch10_code
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile

import report as R
from brain import Brain
from config import sandbox_env
from tinyagent import TinyAgent, Trajectory, gather_limited, tool

ONE_SHOT = ("Complete this Python function. Reply with the complete function (including the signature and any "
            "imports it needs) in one ```python code block.\n\n```python\n{prompt}```")
AGENT = ("You are a careful Python developer. Implement the function below. Use run_python to test your draft "
         "(its docstring examples run automatically; add your own asserts for edge cases), read the output, fix any "
         "problem, and call submit with the final code when it passes. You have at most {rounds} runs.")
MAX_ROUNDS = 5


def load(n: int) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", repo_type="dataset")
    return pq.read_table(path).to_pylist()[:n]


def run(code: str, timeout: int = 10) -> tuple[bool, str]:
    """Execute code in a fresh Python subprocess. Returns (ok, combined output)."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout,
                           env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"})
        out = (p.stdout + p.stderr)[-2500:]
        return p.returncode == 0, out
    except subprocess.TimeoutExpired:
        return False, f"TimeoutExpired: took longer than {timeout}s (infinite loop?)"
    finally:
        os.unlink(path)


def hidden(prob: dict, code: str) -> tuple[bool, str]:
    return run(code + "\n\n" + prob["test"] + f"\n\ncheck({prob['entry_point']})\n")


def doctests(prob: dict) -> str:
    return (f"\n\nif __name__ == '__main__':\n    import doctest\n    _f = doctest.DocTestFinder().find({prob['entry_point']})\n"
            f"    _r = doctest.DocTestRunner()\n    [_r.run(t) for t in _f]\n    print('docstring examples:', _r.summarize(verbose=False))\n")


def extract(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else text


def _error_kind(out: str) -> str:
    m = re.findall(r"^(\w+(?:Error|Exception|Expired)):?", out, re.M)
    return m[-1] if m else ("wrong output" if "Failed example" in out else "other")


async def solve_one_shot(brain: Brain, prob: dict) -> dict:
    r = await brain.ask(ONE_SHOT.format(prompt=prob["prompt"]), max_tokens=2048, temperature=0.0)
    code = extract(r.content)
    ok, out = hidden(prob, code)
    return {"task": prob["task_id"], "pass": ok, "code": code, "error": "" if ok else _error_kind(out),
            "tokens": r.completion_tokens}


async def solve_agent(brain: Brain, prob: dict) -> dict:
    drafts: list[dict] = []
    final: dict = {}

    @tool
    def run_python(code: str) -> str:
        """Run a Python program (your function plus any test code) and see its output.

        Args:
            code: the whole program: imports, the function, and your own asserts or prints
        """
        if len(drafts) >= MAX_ROUNDS:
            return "error: no runs left; call submit with your best code"
        ok, out = run(code + doctests(prob))
        drafts.append({"code": code, "ok": ok, "out": out, "hidden": hidden(prob, code)[0]})
        return ("exit 0\n" if ok else "exit 1 (failed)\n") + out

    @tool
    def submit(code: str) -> str:
        """Submit the final version of the function.

        Args:
            code: the complete function, with imports
        """
        final["code"] = code
        return "submitted"

    agent = TinyAgent(brain, [run_python, submit], AGENT.format(rounds=MAX_ROUNDS), max_turns=MAX_ROUNDS + 3,
                      max_tokens=3072, temperature=0.0, done=lambda: "code" in final)
    traj = await agent.run(f"```python\n{prob['prompt']}```")
    code = final.get("code") or (drafts[-1]["code"] if drafts else extract(traj.answer))
    ok, out = hidden(prob, code)
    first_pass = next((i + 1 for i, d in enumerate(drafts) if d["hidden"]), None)
    return {"task": prob["task_id"], "pass": ok, "code": code, "error": "" if ok else _error_kind(out),
            "runs": len(drafts), "first_hidden_pass": first_pass, "draft_errors": [_error_kind(d["out"]) for d in drafts if not d["ok"]],
            "drafts": [{"code": d["code"], "ok": d["ok"], "out": d["out"][-600:], "hidden": d["hidden"]} for d in drafts],
            "tokens": traj.completion_tokens, "traj": json.loads(traj.to_json())}


@sandbox_env.task
async def sandbox_shard(start: int, stop: int) -> str:
    """A slice of the problems, both conditions; all model-written code runs in THIS pod."""
    probs = load(stop)[start:stop]
    brain = Brain(concurrency=12)
    one = await gather_limited([solve_one_shot(brain, p) for p in probs], limit=12)
    ag = await gather_limited([solve_agent(brain, p) for p in probs], limit=12)
    return json.dumps({"one_shot": one, "agent": ag})


async def main(argv: list[str] | None = None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=int, default=164)
    ap.add_argument("--shards", type=int, default=4)
    a = ap.parse_args(argv or [])
    n = a.problems
    head = [R.intro(
        "A code agent is TinyAgent with one powerful tool: it can run what it writes. The loop is the one every "
        "programmer knows: write, run, read the error, fix. Here Qwen4 solves the HumanEval problems (a Python "
        "function from its docstring, graded by hidden unit tests) twice: once in one shot, once as an agent with "
        f"a run_python tool and up to {MAX_ROUNDS} runs. {n} problems, split across {a.shards} sandbox pods.")]
    R.live(*head, R.progress("sandboxes running", 0.05))
    bounds = [(i * n // a.shards, (i + 1) * n // a.shards) for i in range(a.shards)]
    shards = [json.loads(s) for s in await asyncio.gather(*(sandbox_shard(lo, hi) for lo, hi in bounds))]
    one = [x for s in shards for x in s["one_shot"]]
    ag = [x for s in shards for x in s["agent"]]
    parts = list(head)

    p1, pa = statistics.mean(x["pass"] for x in one), statistics.mean(x["pass"] for x in ag)
    fixed = [(o, g) for o, g in zip(one, ag) if not o["pass"] and g["pass"]]
    broke = [(o, g) for o, g in zip(one, ag) if o["pass"] and not g["pass"]]
    parts.append(R.tiles([("one shot", R.pct(p1), f"{sum(x['pass'] for x in one)}/{n} pass the hidden tests"),
                          ("code agent", R.pct(pa), f"{sum(x['pass'] for x in ag)}/{n} pass"),
                          ("fixed by the loop", str(len(fixed)), "failed one-shot, passed as agent"),
                          ("broken by the loop", str(len(broke)), "passed one-shot, failed as agent")]))

    # every problem, by the run at which it first passed the hidden tests
    parts.append(R.h3("Every problem"))
    cells = []
    for o, g in zip(one, ag):
        k = g.get("first_hidden_pass")
        col = R.GREEN if (g["pass"] and k == 1) else (R.YELLOW if g["pass"] else R.RED)
        ring = f"box-shadow:inset 0 0 0 2px {R.BLUE};" if o["pass"] else ""
        tip = f"{g['task']}: one-shot {'pass' if o['pass'] else 'fail'}; agent {'pass' if g['pass'] else 'fail'} after {g['runs']} run(s)"
        cells.append(f'<span title="{R.esc(tip)}" style="display:inline-block;width:16px;height:16px;margin:1px;'
                     f'border-radius:3px;background:{col};{ring}"></span>')
    parts.append(R.intro("".join(cells) + f'<div style="font-size:12px;color:{R.INK2};margin-top:6px">one square per '
                         f'problem (hover for its id). <span style="color:{R.GREEN}">■</span> agent passed on its first run · '
                         f'<span style="color:{R.YELLOW}">■</span> passed after fixing · <span style="color:{R.RED}">■</span> '
                         f'agent failed · blue outline = one shot also passed</div>'))
    runs_needed = [g["first_hidden_pass"] for g in ag if g["first_hidden_pass"]]
    dist = [(f"{k} run{'s' if k > 1 else ''}", sum(r == k for r in runs_needed)) for k in range(1, MAX_ROUNDS + 1)]
    errs: dict[str, int] = {}
    for g in ag:
        for e in g["draft_errors"]:
            errs[e] = errs.get(e, 0) + 1
    parts.append(R.row(
        R.bars(dist, "runs until a draft passed the hidden tests", fmt="{:.0f}", width=420),
        R.bars(sorted(errs.items(), key=lambda kv: -kv[1])[:8], "what failed in the agent's own runs", fmt="{:.0f}",
               color=R.ORANGE, width=420)))
    # a real fix: the first draft fails the hidden tests and the last one passes them
    real = [g for g in ag if len(g["drafts"]) >= 2 and not g["drafts"][0]["hidden"] and g["drafts"][-1]["hidden"]]
    parts.append(R.explain(notice=f"The agent ran its code {statistics.mean(g['runs'] for g in ag):.1f} times per problem. "
                                  f"{len(fixed)} problem(s) failed in one shot and passed after the loop; {len(broke)} went "
                                  f"the other way. The errors it hit in its own runs were mostly "
                                  f"{', '.join(k for k, _ in sorted(errs.items(), key=lambda kv: -kv[1])[:3]) or 'none'}: "
                                  "the loop turns a silent wrong answer into an error message the model can read. "
                                  f"{len(real)} problem(s) went from a draft that fails the hidden tests to one that "
                                  f"passes. And {sum(1 for g in ag if g['drafts'] and all(not d['ok'] for d in g['drafts']) and g['pass'])} "
                                  "passed in the end although every one of its own runs reported a failure: some "
                                  "HumanEval docstring examples are themselves wrong, so a visible test can mislead."))

    # one fix, as a diff
    ex = min(real, key=lambda g: len(g["drafts"])) if real else None
    if ex:
        a_, b_ = ex["drafts"][0], ex["drafts"][-1]
        diff = "\n".join(difflib.unified_diff(a_["code"].splitlines(), b_["code"].splitlines(), "first draft", "last draft", lineterm=""))
        parts.append(R.h3(f"One fix, up close: {ex['task']}"))
        parts.append(R.row(R.text("first run's output:\n" + a_["out"][-1200:]), R.text(diff[:3000] or "(no change)")))
        parts.append(R.trajectory(Trajectory.from_json(json.dumps(ex["traj"])), f"the agent on {ex['task']}", open_=False))

    still = [g for g in ag if not g["pass"]]
    blind = [g for g in still if g["drafts"] and g["drafts"][-1]["ok"]]   # its own last run passed
    se = R.se_prop(0.5, n)
    parts.append(R.takeaways([
        f"One shot passed {R.pct(p1)}; with a run_python tool and up to {MAX_ROUNDS} runs, {R.pct(pa)} "
        f"({R.gap_words(pa, p1, se * 1.41)}).",
        f"Being able to run code fixed {len(fixed)} problem(s) and broke {len(broke)}: the loop helps when the error "
        "is visible, and can hurt when the agent's own tests are wrong and it 'fixes' correct code to match them.",
        (f"{len(still)} problem(s) still fail; for {len(blind)} of them the agent's own last run passed while the hidden "
         "tests did not, so it had no signal to fix. A code agent is only as good as the tests it can run." if still else
         "Every problem passed in the end; on a harder benchmark the limit is the same one: an agent can only fix "
         "what its own tests can see."),
        "Every line of model-written code ran in a separate sandbox pod with a timeout, never in the agent's own process.",
    ]))
    return parts


if __name__ == "__main__":
    import pathlib
    out = asyncio.run(main(sys.argv[1:]))
    pathlib.Path("ch10_smoke.html").write_text(R.STYLE + "".join(out))
    print("wrote ch10_smoke.html")
