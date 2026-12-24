#!/usr/bin/env bash
# Daily trigger for the private Kaggle runner (GitHub Actions is blocked on billing).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KAGGLE="${KAGGLE_CLI:-$HOME/.local/bin/kaggle}"
SECRETS="${KAGGLE_SECRETS_FILE:-$HOME/.config/cloud-anime-shorts/kaggle_env.json}"
SLUG="akash2970/cloud-anime-shorts-pipeline"

status="$("$KAGGLE" kernels status "$SLUG" 2>/dev/null || true)"
if grep -qE "RUNNING|QUEUED" <<<"$status"; then
  echo "[$(date -u +%FT%TZ)] $SLUG already active; skipping push"
  exit 0
fi

if [[ ! -r "$SECRETS" ]]; then
  echo "[$(date -u +%FT%TZ)] missing Kaggle secrets file: $SECRETS" >&2
  exit 1
fi

umask 077
PUSH_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cloud-anime-kaggle-push.XXXXXX")"
trap 'rm -rf "$PUSH_DIR"' EXIT

cp "$ROOT/kaggle/kernel-metadata.json" "$PUSH_DIR/kernel-metadata.json"
python3 - "$ROOT/kaggle/bootstrap.ipynb" "$SECRETS" "$PUSH_DIR/bootstrap.ipynb" <<'PY'
import json
import sys

src_path, secrets_path, out_path = sys.argv[1:]
with open(secrets_path, encoding="utf-8") as f:
    env = json.load(f)
with open(src_path, encoding="utf-8") as f:
    nb = json.load(f)
marker = "_INJECTED_ENV: dict[str, str] = {}"
cell = nb["cells"][0]
source = "".join(cell["source"])
if marker not in source:
    raise SystemExit("bootstrap.ipynb missing empty _INJECTED_ENV marker")
cell["source"] = source.replace(marker, "_INJECTED_ENV: dict[str, str] = " + repr(env), 1)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f)
PY

for attempt in 1 2 3; do
  if "$KAGGLE" kernels push -p "$PUSH_DIR"; then
    echo "[$(date -u +%FT%TZ)] pushed $SLUG (attempt $attempt)"
    exit 0
  fi
  echo "[$(date -u +%FT%TZ)] push attempt $attempt failed" >&2
  sleep 60
done
exit 1
