"""The whole RL demo, end to end: filter -> GRPO -> serve -> evaluate -> chat.

    python run.py                          # full run (~2 h on the Spark)
    python run.py --smoke                  # 64 puzzles, 2 steps, 30 eval puzzles
    python run.py --skip-train <run>       # reuse an rl run's adapter

Each stage is its own Flyte run or app, so the reports and the adapter outlive this script.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import flyte

HERE = Path(__file__).parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-train", metavar="RUN")
    ap.add_argument("--steps", type=int, default=40)
    a = ap.parse_args()

    flyte.init_from_config(root_dir=HERE)
    from evaluate import evaluate
    from pipeline import rl

    if a.skip_train:
        run_name = a.skip_train
    else:
        kw = dict(n_puzzles=64, steps=2) if a.smoke else dict(steps=a.steps)
        run = flyte.run(rl, **kw)
        print(f"[1/4] rl: {run.url}", flush=True)
        run.wait()
        run_name = run.name

    # A failed or stale revision makes `flyte serve` report failure; start clean.
    subprocess.run(["flyte", "delete", "app", "qwen4-vllm"], cwd=HERE, check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("[2/4] serving base + adapter (cold start ~10 min)", flush=True)
    subprocess.run([sys.executable, "serve_adapter.py", run_name], cwd=HERE, check=False)

    ev = flyte.run(evaluate, **(dict(n=30) if a.smoke else {}))
    print(f"[3/4] evaluate: {ev.url}", flush=True)
    ev.wait()

    from chat_app import chat_app
    app = flyte.serve(chat_app)
    print(f"[4/4] side-by-side chat: {app.url}")


if __name__ == "__main__":
    main()
