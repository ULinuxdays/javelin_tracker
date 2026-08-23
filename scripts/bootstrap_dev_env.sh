#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  echo "✓ Found existing venv at .venv/"
  PY="$ROOT_DIR/.venv/bin/python"
else
  if command -v python3.12 >/dev/null 2>&1; then
    BASE_PY="python3.12"
  elif command -v python3 >/dev/null 2>&1; then
    BASE_PY="python3"
  else
    echo "ERROR: python3 not found. Install Python (3.9–3.12 recommended)." >&2
    exit 1
  fi

  echo "Creating venv at .venv/ using $BASE_PY ..."
  "$BASE_PY" -m venv .venv
  PY="$ROOT_DIR/.venv/bin/python"
fi

echo "Upgrading pip ..."
"$PY" -m pip install --upgrade pip

echo "Installing Throws Tracker (editable) + dev deps ..."
"$PY" -m pip install -e ".[dev]"

echo "Installing biomechanics dependencies (optional, can fail without blocking web app) ..."
if ! "$PY" -m pip install -r requirements.txt; then
  echo "WARNING: Failed to install full biomechanics deps from requirements.txt." >&2
  echo "         The web app will still run, but biomechanics analysis may show as unavailable." >&2
fi

echo ""
echo "Done."
echo "Run the web app:"
echo "  PORT=5001 FLASK_DEBUG=1 ./scripts/dev_webapp.sh"

