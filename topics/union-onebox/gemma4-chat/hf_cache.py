"""Shared Hugging Face cache for onebox pods.

Onebox's bundled S3 (floci) builds each multipart object in one Java byte
array, so it can't store objects over 2 GiB. That rules out
`flyte.prefetch.hf_model` for real model weights. Instead every pod mounts one
cache: ~/.cache/onebox-hf on the host -> /hf-cache in the union-onebox
container (gpu/start-gpu.sh) -> /mnt/hf in the pod (hostPath resolves inside
the onebox container, not on the host). Mounted read-write: huggingface_hub
takes .lock files even when every blob is present.
"""

from __future__ import annotations

import flyte
from kubernetes.client import V1Container, V1HostPathVolumeSource, V1PodSpec, V1Volume, V1VolumeMount

HF_HOME = "/mnt/hf"

hf_cache_pod = flyte.PodTemplate(
    primary_container_name="primary",  # must be "primary"; Resources(...) merge into it
    pod_spec=V1PodSpec(
        containers=[V1Container(name="primary", volume_mounts=[V1VolumeMount(name="hf-cache", mount_path=HF_HOME)])],
        volumes=[V1Volume(name="hf-cache", host_path=V1HostPathVolumeSource(path="/hf-cache", type="DirectoryOrCreate"))],
    ),
)

hf_env_vars = {"HF_HOME": HF_HOME, "HF_HUB_ENABLE_HF_TRANSFER": "0"}
hf_secret = flyte.Secret(key="HF_TOKEN", as_env_var="HF_TOKEN")
