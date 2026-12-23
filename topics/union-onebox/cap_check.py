"""Which onebox pods get the resources they ask for? Each task reports its own cgroup limits.

uv run python cap_check.py
"""

import asyncio
import os

import flyte
from kubernetes.client import V1Container, V1HostPathVolumeSource, V1PodSpec, V1Volume, V1VolumeMount

ASK = flyte.Resources(cpu=3, memory="3Gi")

image = flyte.Image.from_debian_base(name="cap-check", platform=("linux/arm64",)).with_pip_packages(
    "unionai-reuse", "kubernetes"
)

hf_pod = flyte.PodTemplate(
    primary_container_name="primary",
    pod_spec=V1PodSpec(
        containers=[V1Container(name="primary", volume_mounts=[V1VolumeMount(name="hf", mount_path="/mnt/hf")])],
        volumes=[V1Volume(name="hf", host_path=V1HostPathVolumeSource(path="/hf-cache", type="DirectoryOrCreate"))],
    ),
)

plain_env = flyte.TaskEnvironment(name="cap_plain", image=image, resources=ASK)
reuse_env = flyte.TaskEnvironment(
    name="cap_reuse", image=image, resources=ASK, reusable=flyte.ReusePolicy(replicas=1, idle_ttl=60)
)
reuse_pod_env = flyte.TaskEnvironment(
    name="cap_reuse_pod",
    image=image,
    resources=ASK,
    pod_template=hf_pod,
    reusable=flyte.ReusePolicy(replicas=1, idle_ttl=60),
)
reuse_default_env = flyte.TaskEnvironment(
    name="cap_reuse_default", image=image, reusable=flyte.ReusePolicy(replicas=1, idle_ttl=60)
)
driver_env = flyte.TaskEnvironment(
    name="cap_driver",
    image=image,
    resources=flyte.Resources(cpu=1, memory="1Gi"),
    depends_on=[plain_env, reuse_env, reuse_pod_env, reuse_default_env],
)


def _limits(kind: str) -> str:
    def rd(p):
        try:
            return open(p).read().strip()
        except OSError as e:
            return f"? ({e.strerror})"

    mem = rd("/sys/fs/cgroup/memory.max")
    mem = f"{int(mem) / 2**30:.1f}Gi" if mem.isdigit() else mem
    return f"{kind:14s} asked cpu=3 mem=3Gi -> memory.max={mem} cpu.max={rd('/sys/fs/cgroup/cpu.max')} host={os.uname().nodename}"


@plain_env.task
async def plain() -> str:
    return _limits("plain")


@reuse_env.task
async def reuse() -> str:
    return _limits("reuse")


@reuse_pod_env.task
async def reuse_pod() -> str:
    return _limits("reuse+pod")


@reuse_default_env.task
async def reuse_default() -> str:
    return _limits("reuse,no-res").replace("asked cpu=3 mem=3Gi", "asked nothing      ")


@driver_env.task
async def main() -> list[str]:
    out = list(await asyncio.gather(plain(), reuse(), reuse_pod(), reuse_default()))
    print("\n".join(out), flush=True)
    return out


if __name__ == "__main__":
    flyte.init_from_config(os.path.expanduser("~/.flyte/onebox/config.yaml"))
    run = flyte.run(main)
    print(run.url)
    run.wait()
    print("\n".join(run.outputs()[0] if isinstance(run.outputs(), tuple) else run.outputs()))
