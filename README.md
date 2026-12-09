# KinemathX By Uday Thakran

Coach Command Center web app + CLI for capturing throwing sessions, analysing workload/readiness, forecasting trends, and generating coaching reports across javelin, discus, shot, hammer (plus custom events).

[![CI](https://github.com/uday/Javelin/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/uday/Javelin/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-not--published-lightgrey?logo=pypi)](#installation)
[![Python](https://img.shields.io/badge/python-3.9%E2%80%933.12-blue?logo=python)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Status: Alpha](https://img.shields.io/badge/status-alpha-yellow.svg)](CHANGELOG.md)

Note: The CLI binary is available as both `javelin` and `throws`. The web app lives under `javelin_tracker/webapp`. The package was formerly published as `javelin-tracker` and is now `throws-tracker`.

## Highlights

- Multi-event tracking with configurable allowlist (defaults: javelin, discus, shot, hammer)
- Session-RPE workload plus ACWR (rolling and EWMA) and PB flags
- Multi-athlete workflows with teams and role-based scoping (head coach, assistants)
- Web app: dashboard and analytics for saved sessions, session logging, team-aware logs, strength records, forecasts, weekly reports, and metric definitions
- Biomechanics video analysis (experimental): drag & drop upload, pose + kinematic metrics, elite reference comparisons, coaching cues
- Exports with provenance (CSV, Parquet, JSON + metadata); weekly PDF reports
- Import/migration for legacy logs; deterministic demo datasets; CSV roster/session import
- Firestore-backed athlete profiles, strength logs, and metric forecasting

## Installation

Choose the workflow that matches your environment. See `docs/INSTALL.md` for platform notes and troubleshooting.

### PyPI / pipx

```bash
pip install throws-tracker   # formerly published as javelin-tracker
# or
pipx install throws-tracker
```

### From source (developer setup)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[dev]"
```

Set up Firestore before running the tracker. The CLI uses the `default` Firestore workspace unless you set `THROWS_TRACKER_WORKSPACE_ID`.

### Open the web app locally

Use the Firebase CLI and Java to run both emulators with a demo project.

```bash
npx firebase-tools emulators:exec --project demo-kinemathx --only auth,firestore \
  'FIREBASE_PROJECT_ID=demo-kinemathx ./scripts/dev_webapp.sh'
```

The demo project creates temporary Firebase accounts and training records. [Firebase emulators](https://firebase.google.com/docs/emulator-suite/install_and_configure)

Open [http://127.0.0.1:5001](http://127.0.0.1:5001) and select **Create a workspace**. A new workspace starts empty. Log sessions or import a CSV to populate the dashboard.

Flask serves the web app and its API. Firestore stores accounts, sessions, coach connections, athlete profiles, and analysis jobs. The server uses local files as scratch space during video analysis.

## Quick Start

```bash
# Log sessions
javelin log --event javelin --throws "61.4, 60.8, 62.1" --rpe 6 --duration-minutes 55
javelin log --event discus --best 55.3 --fouls 1

# Summaries, plots, and exports
javelin summary --event shot --by week
javelin plot --event javelin --event discus
javelin export --event javelin --to export/sessions

# Weekly PDF reports
javelin weekly-report --athlete esha --event discus --week-ending 2024-06-09
```

Show the active config (allowed events, ACWR thresholds) any time with `javelin config`.

Bootstrap a sandbox dataset with:
```bash
python -m javelin_tracker seed --source demo/demo_sessions.json --force
```

## Biomechanics (video analysis, experimental)

- Web app: open `/biomechanics` for drag & drop analysis, or open a session detail and click “View Biomechanics”.
- Install pose deps: `pip install -r requirements.txt` (includes `opencv-python` + `mediapipe`).
- Dev run (hot reload) on port 5001: `PORT=5001 FLASK_DEBUG=1 ./scripts/dev_webapp.sh`
- Tracking quality knobs: `THROWS_TRACKER_POSE_LANDMARKER_MODEL_VARIANT=heavy|full|lite`, `THROWS_TRACKER_POSE_TIME_SCALE`, `THROWS_TRACKER_POSE_ASSUMED_FPS`.

### Debugging tracking issues (repro harness)

For deterministic reproduction of “anchor points don’t attach to joints” and other tracking bugs, use:
- `debug_assets/README.md`
- `scripts/biomech_repro.py` (`register`, `validate`, `run`)
- `scripts/pose_probe_single_frame.py` (single-frame pose inference probe; writes to `debug_outputs/`)
- `docs/biomechanics_web_ui_path.md` (maps the exact upload→pose→overlay code path)
- `docs/debug_env.md` + `scripts/debug_env.py` (freeze/verify dependency versions)

## Firebase setup

1. In your Firebase project, create the default Cloud Firestore database and enable **Authentication → Sign-in method → Email/Password**. Create a dedicated backend user under **Authentication → Users** (this is not a coach login).
2. Put that account in the ignored local `.env` file:

   | Variable | Value |
   | --- | --- |
   | `FIREBASE_PROJECT_ID` | Your Firebase project ID |
   | `FIREBASE_API_KEY` | The Web API key from the same project |
   | `FIREBASE_BACKEND_EMAIL` | Email of the dedicated Firebase Authentication user |
   | `FIREBASE_BACKEND_PASSWORD` | Password of that user |
   | `SECRET_KEY` | A random Flask signing key |

3. Generate Firestore rules for that user's UID:

   ```bash
   python -m scripts.firebase_setup rules
   ```

   Paste the printed rules into **Firestore Database → Rules**. Cloud Run still uses IAM and bypasses these rules. [Publishing Firestore rules](https://firebase.google.com/docs/rules/manage-deploy)

4. Verify that the backend can query Firestore and save changes in a transaction:

   ```bash
   python -m scripts.firebase_setup check
   ```

### Deploy from the Cloud Run dashboard

Use the same Google Cloud project as Firebase and enable billing. Push the code to GitHub before connecting the repository.

1. In **IAM & Admin → Service Accounts**, create a runtime account such as `kinemathx-run` and grant it **Cloud Datastore User**. In **Secret Manager**, create a random Flask signing secret and grant that account **Secret Manager Secret Accessor** on the secret. [Service identity](https://docs.cloud.google.com/run/docs/configuring/services/service-identity) · [Secrets](https://docs.cloud.google.com/run/docs/configuring/services/secrets)
2. In **Cloud Run → Services → Connect repository**, select **Cloud Build** and connect GitHub. Choose your deployment branch and **Dockerfile** as the build type. Select **Allow public access** so coaches and players can reach the app sign-in page. [Deploy from GitHub](https://docs.cloud.google.com/run/docs/continuous-deployment)
3. In **Containers, Networking, Security**, select `kinemathx-run` as the service account. Under **Variables and Secrets**, enter the settings below. Turn on **Use HTTP/2 end-to-end** so the service can accept videos up to the app's 100 MiB limit. [HTTP/2 settings](https://docs.cloud.google.com/run/docs/configuring/http2) · [Request limits](https://docs.cloud.google.com/run/quotas)

   | Setting | Value |
   | --- | --- |
   | `FIREBASE_PROJECT_ID` | Your Firebase project ID |
   | `FIREBASE_API_KEY` | Your Firebase Web API key |
   | `FLASK_ENV` | `production` |
   | `SESSION_COOKIE_SECURE` | `1` |
   | `SECRET_KEY` | Use **Reference a secret** to select the Flask signing secret |

4. Set memory to **2 GiB** and use **instance-based billing** with a minimum of one instance so video processing can continue after uploads return. The running instance accrues charges while idle. Click **Create** and open the service URL once Cloud Run finishes building the repo. [Cloud Run billing](https://docs.cloud.google.com/run/docs/configuring/billing-settings)

Coaches and players register with their own Firebase Authentication accounts. Coaches see their roster and requests. Players see their connection status and their own linked training records. Accounts from the old local login system need to register with Firebase. Local training history is separate from the new Firebase profiles.

Firestore stores uploaded videos and generated files in chunks because each document has a 1 MiB size limit. Apply the binary field override in [`firestore.indexes.json`](firestore.indexes.json) if configuring production indexes. [Firestore limits](https://firebase.google.com/docs/firestore/quotas)

## Web app features (Coach Command Center)

- **Dashboard & Analytics**
  - Best marks, counts, load in AU, and workload flags calculated from saved sessions.
  - Metric definitions on `/help/metrics`.
- **Sessions & Logs**
  - Fast logging with templates (competition/technical/heavy), Save & Stay / Save & New, sticky recent fields.
  - Team-aware logs and filters; responsive mobile tables.
  - Inline validation (required fields, RPE ranges) and toasts for success/error.
- **Teams & Roles**
  - Teams table (multi-team programs) with team filters across dashboard/logs/analytics/reports.
  - Roles: head coach (full access, imports/exports/teams), assistants (limited), trainer/S&C planned.
- **Athletes**
  - Roster with team assignment, height/weight/BMI, strength benchmarks; inline errors and empty-state guidance.
- **Imports/Exports**
  - CSV roster import; session import; CSV export of sessions. Restricted to head coach.
- **Weight Room**
  - Suggested workouts, manual and quick lift entry, and saved strength sets.
- **Forecasts**
  - Time-series projections per athlete and metric with the fitted model, trend, and fit error (RMSE).
- **Reports**
  - Weekly PDF generation with team filters and window context; report status card; CLI summary refresh.
- **Privacy & Health**
  - Privacy page describing what’s stored and who can see it; `/health` endpoint for uptime checks.

## CLI overview

- `log` – Record a session (best, per-throw distances, RPE, duration, notes, tags, event, athlete/team)
- `summary` – Aggregate by week/month, PB flags, workload totals and risk highlights
- `plot` – Generate distance/volume/workload plots per athlete/event
- `weekly-report` – Produce per-event weekly PDF with tables and plots
- `export` – Write CSV/Parquet/JSON + metadata for reproducible sharing
- `import` – Ingest CSV/JSON from legacy systems, auto-migrating schema
- `config` – Display effective configuration (allowed events, ACWR thresholds)
- `seed` – Populate `data/sessions.json` with deterministic demo data
- `daily` – Show a personalised daily workout routine (DB-driven)
- `predict` / `forecast` – Forecast a metric for an athlete or ID. Supports table, JSON, or CSV output via `--format` and `--to`.
- `strength-log` – Log a strength set (exercise, kg, reps) to the DB

Run `javelin --help` or `javelin <command> --help` for full options.

Forecast examples:

```bash
# Resolve athlete from name or env; show table
javelin forecast --athlete uday --metric throw_distance --days-ahead 10

# JSON to stdout (machine-readable)
javelin forecast --athlete uday --metric throw_distance --format json

# CSV to file
javelin forecast --athlete uday --metric throw_distance --format csv --to export/esha_throw_fc.csv
```

## Multi-athlete workflows

- Attach an athlete identifier whenever you log: `javelin log --event javelin --athlete esha --team varsity --throws ...`.
- Filter summaries, plots, exports, reports, and imports with `--athlete`, `--team`, `--since`, and `--event`.
  Example: `javelin summary --athlete esha --event discus --since 2024-01-01`.
- Set `THROWS_TRACKER_ROLE=athlete` plus `THROWS_TRACKER_DEFAULT_ATHLETE=esha` (legacy `JAVELIN_…` names still work) to scope the CLI to one athlete. Leave unset (coach mode) to aggregate across the roster.

## Configuration

The CLI reads environment variables using the `THROWS_TRACKER_` prefix (legacy `JAVELIN_TRACKER_` is still accepted):

- `THROWS_TRACKER_WORKSPACE_ID` – Firestore workspace for CLI operations (default: `default`)
- `THROWS_TRACKER_CONFIG` – Path to a TOML config with allowed events and ACWR thresholds
- `THROWS_TRACKER_ROLE` – `coach` (default) or `athlete`
- `THROWS_TRACKER_DEFAULT_ATHLETE` – Default athlete name/id in athlete mode
- `THROWS_TRACKER_ENV` – `production` enables safeguards (e.g., blocking `seed` without `--allow-production`)

Inspect the effective config with `javelin config`. See `javelin_tracker/config.py` and `docs/INSTALL.md` for details.

## Data export & reproducibility

- `javelin export --to export/sessions` emits CSV, Parquet, JSON, and a metadata JSON (version, timestamp, schema, applied filters).
- Each export row includes `event`, per-event fields (implement weight, technique, fouls when available), `app_version`, and `generated_at`.
- All date/times use ISO 8601 strings; loads and distances retain original precision.
- Import legacy logs with `javelin import --source legacy.csv --event javelin`; missing `event` values are backfilled and every row is tagged with the current `schema_version`.
- The schema is documented in `docs/schema.md`; methodology and formulas live in `docs/methods.md`.

## Demo sandbox & synthetic data

- `scripts/generate_demo_data.py` creates deterministic demo logs (`demo/demo_sessions.{json,csv}`).
- `javelin seed --source demo/demo_sessions.json --force` loads synthetic sessions into the configured Firestore workspace.
- The Docker entrypoint accepts `THROWS_TRACKER_BOOTSTRAP_DEMO=1` (or legacy `JAVELIN_TRACKER_BOOTSTRAP_DEMO=1`) to seed the container automatically.

More detailed instructions live in `docs/demo-sandbox.md`.

## Docker

Build the container for Cloud Run or local emulator testing.

```bash
docker build --platform linux/amd64 -t throws-tracker .
docker run --rm --platform linux/amd64 -p 8000:8000 \
  -e FIREBASE_PROJECT_ID=demo-kinemathx \
  -e FIRESTORE_EMULATOR_HOST=host.docker.internal:8080 \
  -e FIREBASE_AUTH_EMULATOR_HOST=host.docker.internal:9099 throws-tracker
```

## Development

- `pytest` runs unit tests and the CLI smoke test (`tests/test_smoke_cli.py`).
- `ruff check .` enforces linting and formatting guidelines.
- GitHub Actions (`.github/workflows/ci.yml`) runs lint + tests on Python 3.9, 3.11, and 3.12 for every push or pull request.

To produce an sdist/wheel and publish:

```bash
rm -rf dist
python -m build
twine upload dist/*
```

Release, container, and citation notes live in `docs/RELEASING.md`.

## Documentation & citation

- `docs/methods.md` – citable methods note covering metrics (session‑RPE, ACWR, EWMA) with references.
- `docs/INSTALL.md`, `docs/demo-sandbox.md`, and `docs/RELEASING.md` – platform-specific guides.
- `docs/privacy.md` – FERPA-safe defaults, role-based usage, anonymised demo datasets, and production safeguards.
- `CHANGELOG.md` – every public version and algorithmic adjustments.
- Cite the software via `CITATION.cff` (rendered automatically by GitHub/Zenodo once a DOI is minted).

## Directory layout

- `javelin_tracker/` – CLI commands, metrics, report generation, storage, and DB helpers
- `tests/` – Pytest suite (unit + smoke CLI coverage)
- `demo/` – Synthetic sample data for sandboxing and demos
- `scripts/` – Utility scripts (demo data generator, Docker entrypoint)
- `docs/` – Methodology, installation, compliance, and sandbox guides

Refer to `docs/` for deeper dives into workload calculations, deployment environments, and demo data flows.
