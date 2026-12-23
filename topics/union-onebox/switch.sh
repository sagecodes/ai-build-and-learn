#!/usr/bin/env bash
# Swap the Spark between the Flyte devbox and the Union onebox.
# Both publish host port 30080, so only one can run at a time.
#
#   ./switch.sh onebox   stop devbox, start onebox
#   ./switch.sh devbox   stop onebox, start devbox
#   ./switch.sh status
#
# Why not `flyte stop devbox`: it only pauses the container, and a paused
# container keeps its host ports bound, so onebox fails on 30080.
# And a real stop of the devbox DELETES it: it runs with `docker run --rm`,
# taking its secrets and staged caches with it. See stop_devbox().
set -euo pipefail
cd "$(dirname "$0")"

stop_devbox() {
  # DANGER: flyte-devbox is created with `docker run --rm`. Any real stop
  # deletes the container AND its anonymous volumes (k3s etcd = all Flyte
  # secrets, /var/lib/kubelet = staged hf-cache). Only the named volume
  # `flyte-devbox` (run history, registry, rustfs) survives. A pause keeps
  # everything but also keeps port 30080 bound, so onebox can't start.
  local st
  st=$(docker inspect -f '{{.State.Status}}' flyte-devbox 2>/dev/null || echo missing)
  [ "$st" = missing ] && return 0
  echo "Stopping flyte-devbox DESTROYS it (--rm): secrets + staged model caches are lost." >&2
  read -r -p "Type 'destroy' to continue: " ans
  [ "$ans" = destroy ] || { echo aborted >&2; exit 1; }
  [ "$st" = paused ] && docker unpause flyte-devbox >/dev/null
  docker stop -t 60 flyte-devbox >/dev/null
}

start_devbox() {
  local st
  st=$(docker inspect -f '{{.State.Status}}' flyte-devbox 2>/dev/null || echo missing)
  case "$st" in
    paused)  docker unpause flyte-devbox >/dev/null ;;
    running) ;;
    *)       echo "re-creating devbox (secrets + hf-cache must be restored afterwards)"
             yes | uv run flyte start devbox --gpu ;;
  esac
  echo "devbox: $(docker inspect -f '{{.State.Status}}' flyte-devbox) (UI http://localhost:30080/v2, give k3s ~1 min)"
}

stop_onebox() {
  # `flyte stop onebox` also only pauses (ports stay bound). A real stop is
  # safe here: onebox keeps its data in a volume, and `flyte start onebox`
  # recreates an exited container with the same add-ons.
  local st
  st=$(docker inspect -f '{{.State.Status}}' union-onebox 2>/dev/null || echo missing)
  case "$st" in
    paused)  docker unpause union-onebox >/dev/null; docker stop -t 60 union-onebox >/dev/null ;;
    running) docker stop -t 60 union-onebox >/dev/null ;;
  esac
  echo "onebox: $(docker inspect -f '{{.State.Status}}' union-onebox 2>/dev/null || echo missing)"
}

case "${1:-status}" in
  onebox) stop_devbox; uv run flyte start onebox ;;
  devbox) stop_onebox; start_devbox ;;
  status) docker ps -a --filter name=flyte-devbox --filter name=union-onebox --format '{{.Names}}\t{{.Status}}' ;;
  *) echo "usage: $0 onebox|devbox|status" >&2; exit 2 ;;
esac
