# Union onebox + NVIDIA GPU support, grafted from the Flyte devbox GPU image.
# Both images run k3s v1.34.6; the devbox image carries a self-contained
# nvidia-container-toolkit (its own glibc + ldconfig), a containerd template
# that makes `nvidia` the default runtime, and the k8s device plugin manifest.
ARG ONEBOX_IMAGE=ghcr.io/unionai/onebox:latest
ARG DEVBOX_GPU_IMAGE=cr.flyte.org/flyteorg/flyte-devbox:gpu-latest
FROM ${DEVBOX_GPU_IMAGE} AS nv

FROM ${ONEBOX_IMAGE}
COPY --from=nv /usr/bin/nvidia-container-cli /usr/bin/nvidia-container-runtime /usr/bin/nvidia-ctk /usr/bin/
COPY --from=nv /usr/lib/nvidia/ /usr/lib/nvidia/
COPY --from=nv /usr/lib/aarch64-linux-gnu/ /usr/lib/aarch64-linux-gnu/
COPY --from=nv /sbin/ldconfig /sbin/ldconfig
# libnvidia-ml/libcuda also need libm + librt. The devbox gets them from its
# Postgres glibc (/usr/lib/pg-glibc, the same glibc 2.36 build byte-for-byte);
# without them NVML fails to load: "ERROR_LIBRARY_NOT_FOUND".
COPY --from=nv /usr/lib/pg-glibc/libm.so.6 /usr/lib/pg-glibc/librt.so.1 /usr/lib/aarch64-linux-gnu/
# The toolkit binaries are dynamically linked against this loader. The devbox
# symlinks it into /lib; the onebox (bare k3s) image has no loader at all.
COPY --from=nv /usr/lib/nvidia/ld-linux-aarch64.so.1 /lib/ld-linux-aarch64.so.1
COPY --from=nv /var/lib/rancher/k3s/agent/etc/containerd/config.toml.tmpl /var/lib/rancher/k3s/agent/etc/containerd/config.toml.tmpl
COPY --from=nv /var/lib/rancher/k3s/server/manifests/nvidia-device-plugin.yaml /var/lib/rancher/k3s/server/manifests/nvidia-device-plugin.yaml
# `--gpus all` injects the host driver libs (libcuda, libnvidia-ml) into /usr/lib64.
# Belt and braces: also link the driver libs into the glibc default dir
# (dangling until the container runs). Added while chasing the NVML error,
# whose real cause was the missing libm above; probably not needed, but the
# working build has it and it has not been tested without.
RUN for l in libnvidia-ml.so.1 libcuda.so.1; do \
      /bin/busybox ln -sf /usr/lib64/$l /usr/lib/aarch64-linux-gnu/$l; done
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/lib/nvidia:/usr/lib64
