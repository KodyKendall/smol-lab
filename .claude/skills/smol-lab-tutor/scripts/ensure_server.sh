#!/usr/bin/env bash
# Make sure a smol-lab server is running; print its URL on the last line.
#   ensure_server.sh            reuse a running server, or start one
#   ensure_server.sh --stop     stop the server this script started
# The URL is also saved to ~/.smol-lab/server.url for scripts/lab.py.
set -euo pipefail

STATE="$HOME/.smol-lab"
mkdir -p "$STATE"
# Repo root = four levels up from this script (works through a symlinked skill too).
SCRIPT_DIR="$(cd "$(dirname "$(python3 -c 'import os,sys;print(os.path.realpath(sys.argv[1]))' "$0")")" && pwd)"
REPO="${SMOL_LAB_DIR:-$(cd "$SCRIPT_DIR/../../../.." && pwd)}"

is_smol() { curl -sf --max-time 2 "$1/health" 2>/dev/null | grep -q '"version"'; }
found() {   # report a running server; warn if it's older than the code in the repo
  local url="$1" running wanted
  echo "$url" > "$STATE/server.url"
  running="$(curl -sf --max-time 2 "$url/health" | python3 -c 'import json,sys;print(json.load(sys.stdin)["version"])' 2>/dev/null || true)"
  wanted="$(grep -m1 '^version' "$REPO/pyproject.toml" 2>/dev/null | sed 's/.*"\(.*\)".*/\1/' || true)"
  if [[ -n "$running" && -n "$wanted" && "$running" != "$wanted" ]]; then
    echo "WARNING: the running server is smol-lab $running but the repo is $wanted. Restart it to get" \
         "newer features (e.g. the training-stage models): stop that server (Ctrl+C where it runs) and rerun this script." >&2
  fi
  echo "$url"; exit 0
}

if [[ "${1:-}" == "--stop" ]]; then
  pid="$(cat "$STATE/server.pid" 2>/dev/null || true)"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    pkill -P "$pid" 2>/dev/null || true      # `uv run` doesn't always pass the signal on
    kill "$pid" 2>/dev/null || true
    echo "stopped"
  else
    echo "no server started by this script is running (servers you started yourself: Ctrl+C them)"
  fi
  rm -f "$STATE/server.pid" "$STATE/server.url"
  exit 0
fi

# 1) already running?
if [[ -n "${SMOL_LAB_URL:-}" ]] && is_smol "$SMOL_LAB_URL"; then found "$SMOL_LAB_URL"; fi
if [[ -f "$STATE/server.url" ]] && is_smol "$(cat "$STATE/server.url")"; then found "$(cat "$STATE/server.url")"; fi
for port in $(seq "${SMOL_LAB_FIRST_PORT:-8765}" "${SMOL_LAB_LAST_PORT:-8814}"); do
  if is_smol "http://127.0.0.1:$port"; then found "http://127.0.0.1:$port"; fi
done

# 2) start one
if [[ ! -f "$REPO/pyproject.toml" ]] || ! grep -q 'name = "smol-lab"' "$REPO/pyproject.toml"; then
  echo "ERROR: smol-lab repo not found at $REPO (set SMOL_LAB_DIR)" >&2; exit 1
fi
command -v uv >/dev/null || { echo "ERROR: uv is not installed (https://docs.astral.sh/uv/)" >&2; exit 1; }
LOG="$STATE/server.log"
echo "starting smol-lab (first run downloads ~6.6 GB of weights; later starts take ~10-20 s)..." >&2
# Background the server itself with every stream redirected, so nothing keeps this
# script's stdout open (a pipe like `ensure_server.sh | tail` would otherwise hang).
cd "$REPO"
nohup uv run smol-lab --preload smollm3,smollm3-base > "$LOG" 2>&1 < /dev/null &
echo $! > "$STATE/server.pid"

for _ in $(seq 1 900); do                       # up to 15 min (first-time download)
  url="$(grep -o 'UI:  http://[0-9.:]*' "$LOG" 2>/dev/null | head -1 | sed 's/UI:  //' || true)"
  if [[ -n "$url" ]] && is_smol "$url"; then found "$url"; fi
  if ! kill -0 "$(cat "$STATE/server.pid")" 2>/dev/null; then
    echo "ERROR: server exited. Last log lines:" >&2; tail -20 "$LOG" >&2; exit 1
  fi
  sleep 1
done
echo "ERROR: server did not become ready; see $LOG" >&2; exit 1
