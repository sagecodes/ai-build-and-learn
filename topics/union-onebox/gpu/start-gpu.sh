#!/usr/bin/env bash
# Start Union onebox with the Spark's GPU.
# `flyte start onebox` has no --gpus flag, so this runs the container itself,
# with the plugin's exact docker-run args plus `--gpus all`, on onebox-gpu:local
# (see Dockerfile). Then `flyte start onebox` adopts the running container and
# writes ~/.flyte/onebox/config.yaml. Data (postgres + bucket + license) lives
# in the `union-onebox` volume and survives this.
#
# /hf-cache: a host folder shared by every pod as a Hugging Face cache (pods
# hostPath-mount /hf-cache, which resolves inside this container). Onebox's
# bundled S3 can't hold objects over 2 GiB, so big weights must bypass it.
#
# Note: `flyte update onebox` would swap back to the stock (no-GPU) image.
# To upgrade: docker pull ghcr.io/unionai/onebox:latest, rebuild, rerun this.
set -euo pipefail
cd "$(dirname "$0")"
ADDONS=${ADDONS:-logs,metrics,image-builder,apps}
ORG=${ORG:-onebox}

docker build -q -t onebox-gpu:local . >/dev/null
if docker inspect union-onebox >/dev/null 2>&1; then
  docker rm -f union-onebox >/dev/null   # container only; the named volume stays
fi
docker volume inspect union-onebox >/dev/null 2>&1 || \
  docker volume create --label ai.union.onebox.organization="$ORG" union-onebox >/dev/null
mkdir -p ~/.flyte/onebox/kube "$HOME/.cache/onebox-hf"
docker run --detach --privileged --gpus all --name union-onebox \
  --label ai.union.onebox.addons="$ADDONS" \
  --label ai.union.onebox.apple-silicon=false \
  --env ONEBOX_ADDONS="$ADDONS" --env ONEBOX_ORGANIZATION="$ORG" \
  --publish 30080:30080 --publish 30566:30566 --publish 36443:6443 \
  --volume union-onebox:/var/lib/rancher/k3s/storage \
  --volume "$HOME/.flyte/onebox/kube:/.kube" \
  --volume "$HOME/.cache/onebox-hf:/hf-cache" \
  onebox-gpu:local >/dev/null
cd .. && uv run flyte start onebox
./load-secrets.sh || echo "secrets not restored; run ./load-secrets.sh" >&2
