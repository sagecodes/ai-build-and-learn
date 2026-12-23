#!/usr/bin/env bash
# (Re)create Union onebox secrets from a .env file. Needed after every onebox
# container recreate (./gpu/start-gpu.sh): secrets are k8s Secrets in k3s
# state, which a recreate drops. Runs, data and the license live in Postgres
# on the union-onebox volume and survive; secrets do not.
#
#   ./load-secrets.sh                         # HF_TOKEN from ../qwen4/.env
#   ./load-secrets.sh path/to/.env KEY1 KEY2  # other keys / file
# Values are passed via a 0600 temp file, never on a command line or stdout.
set -euo pipefail
cd "$(dirname "$0")"
ENV_FILE=${1:-../qwen4/.env}
shift || true
KEYS=("$@"); [ ${#KEYS[@]} -gt 0 ] || KEYS=(HF_TOKEN)
CFG=(--config "$HOME/.flyte/onebox/config.yaml")
umask 077
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
existing=$(uv run flyte "${CFG[@]}" get secret 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g')
for k in "${KEYS[@]}"; do
  grep -E "^\s*(export\s+)?$k\s*=" "$ENV_FILE" | tail -1 \
    | sed -E 's/^[^=]*=\s*//; s/^["'"'"']//; s/["'"'"']\s*$//' | tr -d '\n' > "$tmp"
  [ -s "$tmp" ] || { echo "$k: not in $ENV_FILE" >&2; continue; }
  if grep -qw "$k" <<<"$existing"; then
    uv run flyte "${CFG[@]}" delete secret "$k" >/dev/null 2>&1 || true
  fi
  uv run flyte "${CFG[@]}" create secret "$k" --from-file "$tmp" >/dev/null && echo "$k: set"
done
