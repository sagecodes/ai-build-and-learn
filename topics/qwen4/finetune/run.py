"""Launch the fine-tuning demo: ONE Flyte run, data -> train -> serve -> evaluate -> chat.

    python run.py                    # LoRA, full run (~3 h on the Spark)
    python run.py --method fft       # full fine-tune of every BF16 weight
    python run.py --smoke            # 40 prompts, 4 steps, 12 eval problems: checks every stage
    python run.py --task emotion     # emotion classification (dair-ai/emotion), LoRA

Same as `flyte run pipeline.py finetune --method lora [--n_prompts 40 --max_steps 4 --eval_n 12]`.
Everything happens inside the run (the vLLM redeploy and the chat app included), so this
script only starts it and prints the link; closing it doesn't stop anything.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import flyte


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["math", "emotion"], default="math")
    ap.add_argument("--method", choices=["lora", "fft"], default="lora")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-prompts", type=int, default=800)
    ap.add_argument("--eval-n", type=int, default=250)
    a = ap.parse_args()

    flyte.init_from_config(root_dir=Path(__file__).parent)
    from pipeline import finetune, finetune_emotion

    if a.task == "emotion":
        kw = dict(n_train=80, max_steps=4, eval_n=60) if a.smoke else {}
        run = flyte.run(finetune_emotion, **kw)
        print(f"finetune pipeline (emotion): {run.url}")
        return

    kw = (dict(n_prompts=40, max_steps=4, eval_n=12) if a.smoke
          else dict(n_prompts=a.n_prompts, eval_n=a.eval_n))
    kw["method"] = a.method
    run = flyte.run(finetune, **kw)
    print(f"finetune pipeline ({a.method}): {run.url}")


if __name__ == "__main__":
    main()
