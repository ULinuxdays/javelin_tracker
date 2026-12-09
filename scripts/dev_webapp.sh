#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PORT="${PORT:-5001}"

# NOTE: Ports <1024 require sudo on macOS/Linux.
if [[ "$PORT" =~ ^[0-9]+$ ]] && (( PORT < 1024 )); then
  echo "WARNING: PORT=$PORT is a privileged port (<1024). Use PORT=5001 (recommended) unless running with sudo." >&2
fi

bootstrap_if_needed() {
  if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    if "$ROOT_DIR/.venv/bin/python" -c "import flask, dotenv, google.auth" >/dev/null 2>&1; then
      return 0
    fi
  fi
  echo "Bootstrapping local virtualenv in .venv/ ..."
  "$ROOT_DIR/scripts/bootstrap_dev_env.sh"
}

if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  PY="$ROOT_DIR/.venv/bin/python"
  if ! "$PY" -c "import flask, dotenv, google.auth" >/dev/null 2>&1; then
    bootstrap_if_needed
    PY="$ROOT_DIR/.venv/bin/python"
  fi
else
  bootstrap_if_needed
  PY="$ROOT_DIR/.venv/bin/python"
fi

export PORT
export FLASK_DEBUG="${FLASK_DEBUG:-1}"
export PYTHONPATH="${PYTHONPATH:-$ROOT_DIR}"

echo "Starting web app on http://127.0.0.1:${PORT} ..."
exec "$PY" -m flask --app javelin_tracker.webapp run --host 127.0.0.1 --port "$PORT" --without-threads
