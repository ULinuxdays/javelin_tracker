#!/usr/bin/env bash
set -euo pipefail

BOOTSTRAP_DEMO="${THROWS_TRACKER_BOOTSTRAP_DEMO:-${JAVELIN_TRACKER_BOOTSTRAP_DEMO:-0}}"

if [[ "${BOOTSTRAP_DEMO}" != "0" ]]; then
  echo "[entrypoint] Seeding demo data into Firestore"
  python -m javelin_tracker seed --source /app/demo/demo_sessions.json --force --verbose || true
fi

exec "$@"
