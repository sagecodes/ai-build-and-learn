"""Does onebox run reusable containers? Module state survives across calls if so.

uv run python reuse_check.py
"""

import asyncio
import os
import socket

import flyte
from kubernetes.client import V1Container, V1HostPathVolumeSource, V1PodSpec, V1Volume, V1VolumeMount

hf_cache_pod = flyte.PodTemplate(
    primary_container_name="primary",
    pod_spec=V1PodSpec(
        containers=[V1Container(name="primary", volume_mounts=[V1VolumeMount(name="hf", mount_path="/mnt/hf")])],
        volumes=[V1Volume(name="hf", host_path=V1HostPathVolumeSource(path="/hf-cache", type="DirectoryOrCreate"))],
    ),
)

image = flyte.Image.from_debian_base(name="reuse-check", platform=("linux/arm64",)).with_pip_packages(
    "unionai-reuse", "kubernetes"
)

reuse_env = flyte.TaskEnvironment(
    name="reuse_check",
    image=image,
    resources=flyte.Resources(cpu=3, memory="6Gi"),
    reusable=flyte.ReusePolicy(replicas=1, idle_ttl=120),
    pod_template=hf_cache_pod if os.environ.get("WITH_POD", "0") == "1" else None,
)

driver_env = reuse_env.clone_with(name="reuse_check_driver", reusable=None, depends_on=[reuse_env])

_calls = 0


@reuse_env.task
async def probe(i: int) -> str:
    global _calls
    _calls += 1
    try:
        os.makedirs("/mnt/hf/.write_test", exist_ok=True); os.rmdir("/mnt/hf/.write_test"); w = "writable"
    except OSError as e:
        w = f"NOT writable ({e.strerror})"
    return f"call {i}: uid={os.getuid()} gid={os.getgid()} /mnt/hf {w} pid={os.getpid()} host={socket.gethostname()} calls_in_this_process={_calls} /mnt/hf={sorted(os.listdir('/mnt/hf')) if os.path.isdir('/mnt/hf') else 'MISSING'}"


@driver_env.task
async def main(n: int = 4) -> list[str]:
    out = []
    for i in range(n):  # serial, so one replica serves every call
        out.append(await probe(i))
    print("\n".join(out), flush=True)
    return out


if __name__ == "__main__":
    flyte.init_from_config(os.path.expanduser("~/.flyte/onebox/config.yaml"))
    run = flyte.run(main, n=4)
    print(run.url)
    run.wait()
    print(run.outputs())
