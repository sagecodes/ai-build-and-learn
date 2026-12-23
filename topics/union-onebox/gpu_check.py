"""Smoke test: a Union onebox task that gets the Spark's GB10 GPU."""
import subprocess

import flyte

env = flyte.TaskEnvironment(
    name="gpu_check",
    resources=flyte.Resources(cpu=2, memory="4Gi", gpu=1),
)


@env.task
def nvidia_smi() -> str:
    out = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    print(out.stdout or out.stderr)
    return out.stdout or out.stderr
