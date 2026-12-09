from __future__ import annotations

import json
import csv
import logging
import os
import secrets
import uuid
from datetime import datetime, date
from functools import wraps
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote
from datetime import timedelta as datetime_timedelta

from dotenv import load_dotenv
from flask import (
    Flask,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session as flask_session,
    url_for,
)
from .. import artifacts, firebase_auth, firestore, services, storage
from ..reports import generate_weekly_report
from ..constants import DEFAULT_ATHLETE_PLACEHOLDER
from ..models import DEFAULT_EVENT, lookup_benchmark_value
from . import coaching
from .routes_biomechanics import register_biomechanics_api

BASE_DIR = Path(__file__).resolve().parents[2]
WEBAPP_DATA = BASE_DIR / "data" / "webapp"


def create_app() -> Flask:
    load_dotenv(BASE_DIR / ".env", override=False)
    WEBAPP_DATA.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
    app = Flask(
        __name__,
        static_folder=str(Path(__file__).parent / "static"),
        template_folder=str(Path(__file__).parent / "templates"),
    )
    env_secret = os.environ.get("THROWS_TRACKER_SECRET") or os.environ.get("JAVELIN_TRACKER_SECRET") or os.environ.get(
        "SECRET_KEY"
    )
    if not env_secret and os.environ.get("FLASK_ENV") == "production":
        raise RuntimeError("SECRET_KEY/THROWS_TRACKER_SECRET must be set in production.")
    app.secret_key = env_secret or "dev-secret"
    app.config.update(
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "0") == "1",
        PERMANENT_SESSION_LIFETIME=datetime_timedelta(hours=8),
        SESSION_REFRESH_EACH_REQUEST=False,
        PREFERRED_URL_SCHEME="https" if os.environ.get("FORCE_HTTPS", "0") == "1" else "http",
    )

    @app.before_request
    def load_user() -> None:
        user_id = flask_session.get("user_id") if flask_session.get("auth_provider") == "firebase" else None
        g.user = _get_user_by_id(user_id) if user_id else None
        if g.user and not _is_player():
            g.workspace = storage.workspace(_workspace_dir(g.user["id"]))
            g.workspace.__enter__()

    @app.teardown_request
    def reset_workspace(_error) -> None:
        workspace = g.pop("workspace", None)
        if workspace is not None:
            workspace.__exit__(None, None, None)

    @app.errorhandler(firestore.FirestoreError)
    def firebase_unavailable(error):
        app.logger.warning("Firestore unavailable (%s)", error.code)
        return jsonify({"error": str(error)}), 503

    register_routes(app)
    register_api(app)
    return app


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not getattr(g, "user", None):
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


def require_role(*roles: str):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            user = getattr(g, "user", None)
            role = user.get("role") if user else None
            if role not in roles:
                return jsonify({"error": "forbidden"}), 403
            return func(*args, **kwargs)

        return wrapper

    return decorator


def coach_required(view):
    @login_required
    @wraps(view)
    def wrapped(*args, **kwargs):
        if _is_player():
            abort(403)
        return view(*args, **kwargs)

    return wrapped


def _is_player() -> bool:
    return bool(g.user and g.user.get("role") == "player")


def _workspace_dir(user_id: str) -> Path:
    return WEBAPP_DATA / "userspace" / user_id


def _coaching_token() -> str:
    token = flask_session.get("coaching_csrf")
    if not token:
        token = flask_session["coaching_csrf"] = secrets.token_urlsafe(32)
    return token


def _check_coaching_token() -> None:
    token = flask_session.get("coaching_csrf")
    if not token or not secrets.compare_digest(token.encode(), request.form.get("csrf_token", "").encode()):
        abort(400, description="Reload the page before submitting this form.")


def _coach_profile(account: dict[str, Any], saved: dict[str, Any] | None) -> dict[str, Any]:
    details = {field: saved.get(field, "") if saved is not None else "" for field in coaching.PROFILE_LIMITS}
    return {
        **details,
        "coach_id": account["id"],
        "display_name": details["display_name"] or account["name"],
        "contact_email_uri": f"mailto:{quote(details['contact_email'], safe='@')}",
        "accepting_requests": bool(saved["accepting_requests"]) if saved is not None else True,
    }


def register_routes(app: Flask) -> None:
    @app.route("/")
    def index():
        if g.get("user"):
            return redirect(url_for("dashboard"))
        return redirect(url_for("landing"))

    @app.route("/landing")
    def landing():
        if g.get("user"):
            return redirect(url_for("dashboard"))
        return render_template("landing.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        error = None
        account_type = request.form.get("account_type", request.args.get("account_type", ""))
        if request.method == "POST":
            email = (request.form.get("email") or "").strip().lower()
            password = request.form.get("password") or ""
            try:
                identity = firebase_auth.sign_in(email, password)
                user = _get_user_by_id(identity["id"])
                user_type = "player" if user and user.get("role") == "player" else "coach"
                if user is None:
                    error = "Create your KinemathX profile using the same email and password on the registration page."
                elif account_type not in ("", user_type):
                    error = "Check your account type, email, and password."
                else:
                    return _start_user_session(user["id"])
            except firebase_auth.AccountError as exc:
                error = str(exc)
        return render_template("login.html", error=error, account_type=account_type, page_slug="login")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        error = None
        account_type = request.form.get("account_type", request.args.get("account_type", "coach"))
        if request.method == "POST":
            name = (request.form.get("name") or "").strip()
            email = (request.form.get("email") or "").strip().lower()
            password = request.form.get("password") or ""
            if account_type not in ("coach", "player"):
                error = "Choose a coach or player account."
            elif len(name) > 120 or (not name and account_type == "player"):
                error = "Enter a name of 120 characters or fewer."
            elif not email or len(email) > 254 or not password:
                error = "Email and password are required."
            elif len(password) < 8:
                error = "Use a password with at least 8 characters."
            else:
                try:
                    # Confirm server access before creating an identity in Firebase Auth.
                    firestore.get_store().get(_email_index(email))
                    identity = _registration_identity(email, password)
                    user = _create_user(identity=identity, name=name or "Coach", account_type=account_type)
                    if user is not None:
                        return _start_user_session(user["id"])
                    error = "Account already exists for that email."
                except firebase_auth.AccountError as exc:
                    error = str(exc)
        return render_template("register.html", error=error, account_type=account_type, page_slug="register")

    @app.post("/logout")
    def auth_logout():
        flask_session.clear()
        return redirect(url_for("login"))

    @app.route("/dashboard")
    @login_required
    def dashboard():
        if _is_player():
            connection = _player_request()
            account = _get_user_by_id(connection["coach_id"]) if connection else None
            coach = _coach_profile(account, coaching.coach_profile(account["id"])) if account else None
            profile = _player_profile()
            return render_template(
                "player_dashboard.html", page_slug="dashboard", page_title="Player dashboard",
                connection=connection, coach=coach, csrf_token=_coaching_token(),
                profile=profile, analyses=_player_analyses(limit=3) if profile else [],
            )
        return render_template(
            "dashboard.html",
            page_slug="dashboard",
        )

    @app.route("/sessions")
    @coach_required
    def sessions_page():
        return render_template("sessions.html", page_slug="sessions")

    @app.route("/sessions/<session_id>")
    @login_required
    def session_detail_page(session_id: str):
        visible = _visible_session(session_id)
        if visible is None:
            abort(404)
        _, record = visible
        biomechanics = storage.read_session_biomechanics(record)
        return render_template(
            "session_detail.html",
            page_slug="player_logs" if _is_player() else "sessions",
            page_title="Session details",
            session_record=record,
            biomechanics=biomechanics,
        )

    @app.route("/logs")
    @login_required
    def logs_page():
        if _is_player():
            connection = _player_request()
            profile = _player_profile()
            return render_template(
                "player_logs.html", page_slug="player_logs", page_title="My training logs",
                sessions=sorted(_visible_sessions(), key=lambda row: row.get("date") or "", reverse=True),
                strength_logs=_load_strength_logs(connection["coach_id"], athlete_id=profile["id"]) if profile else [],
            )
        return render_template("logs.html", page_slug="logs")

    @app.get("/player/performance")
    @login_required
    def player_performance():
        if not _is_player():
            abort(403)
        profile = _player_profile()
        return render_template(
            "player_performance.html", page_slug="player_performance", page_title="Performance analysis",
            profile=profile, analyses=_player_analyses() if profile else [],
        )

    @app.get("/coaches")
    @login_required
    def coach_directory():
        if not _is_player():
            abort(403)
        query = request.args.get("q", "").strip()[:160]
        search = query.casefold()
        profiles = coaching.coach_profiles()
        coaches = []
        for account in _load_users():
            if account.get("role") == "player":
                continue
            profile = _coach_profile(account, profiles.get(account["id"]))
            if profile["accepting_requests"] and any(
                search in profile[field].casefold()
                for field in ("display_name", "organization", "location", "specialties")
            ):
                coaches.append(profile)
        coaches.sort(key=lambda profile: profile["display_name"].casefold())
        return render_template(
            "coach_directory.html", page_slug="coach_directory", page_title="Find a coach",
            coaches=coaches, connection=_player_request(), query=query,
        )

    @app.get("/coaches/<coach_id>")
    @login_required
    def view_coach_profile(coach_id: str):
        account = _get_user_by_id(coach_id)
        if account is None or account.get("role") == "player":
            abort(404)
        profile = _coach_profile(account, coaching.coach_profile(coach_id))
        connection = _player_request() if _is_player() else None
        own_profile = g.user["id"] == coach_id
        active_connection = connection and connection["status"] in ("pending", "approved")
        linked_coach = bool(active_connection and connection["coach_id"] == coach_id)
        if not own_profile and (not _is_player() or not (profile["accepting_requests"] or linked_coach)):
            abort(404)
        return render_template(
            "coach_profile.html", page_slug="coach_profile" if own_profile else "coach_directory",
            page_title=profile["display_name"], profile=profile, own_profile=own_profile,
            connection=connection if active_connection else None, linked_coach=linked_coach,
            csrf_token=_coaching_token(),
        )

    @app.route("/coach/profile", methods=["GET", "POST"])
    @coach_required
    def edit_coach_profile():
        coach_id = g.user["id"]
        profile = _coach_profile(g.user, coaching.coach_profile(coach_id))
        errors = {}
        if request.method == "POST":
            _check_coaching_token()
            for field, limit in coaching.PROFILE_LIMITS.items():
                value = request.form.get(field, "").strip()
                profile[field] = value
                if len(value) > limit:
                    errors[field] = f"Use {limit} characters or fewer."
            if not profile["display_name"]:
                errors["display_name"] = "Enter the name players should see."
            contact_email = profile["contact_email"]
            if (
                contact_email
                and "contact_email" not in errors
                and not coaching.CONTACT_EMAIL_PATTERN.fullmatch(contact_email)
            ):
                errors["contact_email"] = "Enter a valid email address."
            profile["accepting_requests"] = request.form.get("accepting_requests") == "1"
            if not errors:
                coaching.save_coach_profile(profile)
                flash("Coach profile updated.", "success")
                return redirect(url_for("edit_coach_profile"))
        return render_template(
            "edit_coach_profile.html", page_slug="coach_profile", page_title="Edit coach profile",
            profile=profile, errors=errors, limits=coaching.PROFILE_LIMITS, csrf_token=_coaching_token(),
        ), 422 if errors else 200

    @app.post("/player/coach-request")
    @login_required
    def request_coach():
        if not _is_player():
            abort(403)
        _check_coaching_token()
        coach_id = request.form.get("coach_id", "").strip()
        email = request.form.get("coach_email", "").strip().lower()
        coach = _get_user_by_id(coach_id) if coach_id else _get_user_by_email(email)
        if not coach or coach["role"] == "player":
            flash("Choose a coach from the directory." if coach_id else "Enter the email address your coach uses for KinemathX.", "error")
        else:
            try:
                coaching.send_request(g.user["id"], coach["id"])
                profile = _coach_profile(coach, coaching.coach_profile(coach["id"]))
                flash(f"Request sent to {profile['display_name']}.", "success")
                if coach_id:
                    return redirect(url_for("view_coach_profile", coach_id=coach_id))
            except coaching.CoachingError as exc:
                flash(str(exc), "error")
        return redirect(url_for("coach_directory" if coach_id else "dashboard"))

    @app.post("/player/coach-request/<int:request_id>/cancel")
    @login_required
    def cancel_coach_request(request_id: int):
        if not _is_player():
            abort(403)
        _check_coaching_token()
        try:
            coaching.cancel_request(g.user["id"], request_id)
            flash("Request cancelled.", "success")
        except coaching.CoachingError as exc:
            flash(str(exc), "error")
        return redirect(url_for("dashboard"))

    @app.get("/coach/player-requests")
    @coach_required
    def player_requests():
        records = coaching.coach_requests(g.user["id"])
        roster = _list_athletes(g.user["id"])
        athletes = {row["id"]: row for row in roster}
        linked_ids = {row["athlete_id"] for row in records if row["status"] == "approved"}
        users = {user["id"]: user for user in _load_users()}
        return render_template(
            "player_requests.html", page_slug="player_requests",
            invitations=[(row, users.get(row["player_id"])) for row in records if row["status"] == "pending"],
            connected=[(row, users.get(row["player_id"]), athletes.get(row["athlete_id"])) for row in records if row["status"] == "approved"],
            available_profiles=[row for row in roster if row["id"] not in linked_ids],
            csrf_token=_coaching_token(),
        )

    @app.post("/coach/player-requests/<int:request_id>")
    @coach_required
    def review_player_request(request_id: int):
        _check_coaching_token()
        decision = request.form.get("decision")
        if decision not in ("approve", "decline"):
            abort(400)
        try:
            if decision == "approve":
                _sync_athletes_from_sessions(g.user["id"])
            coaching.review_request(
                g.user["id"], request_id, decision,
                request.form.get("profile", ""), request.form.get("roster_name", "").strip(),
            )
            flash("Player added to your roster." if decision == "approve" else "Request declined.", "success")
        except coaching.CoachingError as exc:
            flash(str(exc), "error")
        return redirect(url_for("player_requests"))

    @app.route("/biomechanics")
    @coach_required
    def biomechanics_page():
        return render_template("biomechanics.html", page_slug="biomechanics", page_title="Biomechanics")

    @app.route("/analytics")
    @coach_required
    def analytics_page():
        return render_template("analytics.html", page_slug="analytics")

    @app.route("/throwai")
    @coach_required
    def training_page():
        return render_template("throwai.html", page_slug="throwai", page_title="Forecasts")

    @app.route("/weight-room")
    @coach_required
    def weight_room_page():
        return render_template("weight_room.html", page_slug="weightroom")

    @app.route("/reports")
    @coach_required
    def reports_page():
        return render_template("reports.html", page_slug="reports")

    @app.route("/athletes")
    @coach_required
    def athletes_page():
        return render_template("athletes.html", page_slug="athletes")

    @app.route("/help/metrics")
    @login_required
    def metrics_help():
        return render_template("metrics_explainer.html", page_slug="metrics_help", page_title="Training metrics")

    @app.route("/quickstart")
    @login_required
    def quickstart_page():
        return render_template("quickstart.html", page_slug="quickstart", page_title="Quick start guide")

    @app.route("/privacy")
    def privacy():
        return render_template("privacy.html", page_slug="privacy", page_title="Privacy & data")

    @app.route("/health")
    def health():
        return jsonify({"status": "ok"}), 200


def register_api(app: Flask) -> None:
    register_biomechanics_api(app, visible_session=_visible_session, workspace_dir=_workspace_dir)

    @app.get("/api/sessions")
    @login_required
    def api_sessions():
        sessions = _visible_sessions()
        if _is_player():
            sessions = [
                {key: value for key, value in row.items() if key != "biomechanics_result_path"}
                for row in sessions
            ]
        return jsonify({"sessions": sessions})

    @app.post("/api/sessions")
    @coach_required
    def api_create_session():
        payload = request.get_json(force=True) or {}
        for field in ("best", "rpe", "duration_minutes", "implement_weight_kg", "fouls"):
            if payload.get(field) == "":
                payload[field] = None
        athlete_name = (payload.get("athlete") or DEFAULT_ATHLETE_PLACEHOLDER).strip() or DEFAULT_ATHLETE_PLACEHOLDER
        team_name = (payload.get("team") or "Unassigned").strip() or "Unassigned"
        try:
            result = services.build_session_from_inputs(
                date_text=payload.get("date"),
                best=payload.get("best"),
                throws=payload.get("throws"),
                rpe=payload.get("rpe"),
                notes=payload.get("notes"),
                tags=payload.get("tags"),
                duration_minutes=payload.get("duration_minutes"),
                athlete=athlete_name,
                team=team_name,
                event=payload.get("event") or DEFAULT_EVENT,
                implement_weight_kg=payload.get("implement_weight_kg"),
                technique=payload.get("technique"),
                fouls=payload.get("fouls"),
            )
        except Exception as exc:  # pragma: no cover - surfacing to client
            return jsonify({"error": str(exc)}), 400

        team_id = _get_or_create_team(g.user["id"], team_name)
        athlete_id = _get_or_create_athlete(g.user["id"], athlete_name, team_id)
        session_dict = result.session.to_dict()
        session_dict["id"] = uuid.uuid4().hex
        session_dict["athlete_id"] = athlete_id
        session_dict["athlete_hash"] = uuid.uuid5(uuid.NAMESPACE_DNS, athlete_name).hex[:12]
        session_dict["event"] = payload.get("event") or DEFAULT_EVENT
        session_dict["team"] = team_name
        session_dict["team_id"] = team_id
        _append_session(g.user["id"], session_dict, record_best_throw=True)
        summary = _build_summary(_load_sessions(g.user["id"]), group="week")
        return jsonify({"session": session_dict, "summary": summary})

    @app.delete("/api/sessions/<session_id>")
    @coach_required
    def api_delete_session(session_id: str):
        removed = _delete_session(g.user["id"], session_id)
        if not removed:
            return jsonify({"error": "Session not found"}), 404
        return jsonify({"status": "ok"})

    @app.get("/api/summary")
    @login_required
    def api_summary():
        group = request.args.get("group", "week")
        team = request.args.get("team", "all")
        try:
            summary = _build_summary(_visible_sessions(), group=group, team=team)
        except Exception as exc:  # pragma: no cover
            return jsonify({"error": str(exc)}), 400
        return jsonify(summary)

    @app.get("/api/summary/table")
    @login_required
    def api_summary_table():
        group = request.args.get("group", "week")
        summary = _build_summary(_visible_sessions(), group=group)
        table = summary.get("table", "")
        return jsonify({"table": table})

    @app.post("/api/reports/weekly")
    @coach_required
    def api_weekly_report():
        payload = request.get_json(force=True) or {}
        athlete = (payload.get("athlete") or "").strip()
        if not athlete:
            return jsonify({"error": "athlete is required"}), 400
        events_raw = payload.get("events") or []
        if isinstance(events_raw, str):
            events = [chunk.strip() for chunk in events_raw.split(",") if chunk.strip()]
        else:
            events = [str(e).strip() for e in events_raw if str(e).strip()]
        team_name = (payload.get("team") or "").strip() or None
        if team_name == "all":
            team_name = None
        school_name = (payload.get("school") or "").strip() or None
        week_ending_raw = (payload.get("week_ending") or "").strip()
        week_ending: date | None = None
        if week_ending_raw:
            try:
                week_ending = datetime.fromisoformat(week_ending_raw).date()
            except Exception:
                return jsonify({"error": "week_ending must be YYYY-MM-DD"}), 400

        sessions = storage.load_sessions()
        if team_name:
            sessions = [
                row for row in sessions
                if (row.get("team") or "Unassigned").casefold() == team_name.casefold()
            ]
        output_dir = WEBAPP_DATA / "userspace" / g.user["id"] / "reports"
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            pdf_paths = generate_weekly_report(
                sessions,
                athlete=athlete,
                events=events or None,
                week_ending=week_ending,
                output_dir=output_dir,
                team_name=team_name,
                school_name=school_name,
            )
        except Exception as exc:  # pragma: no cover
            return jsonify({"error": str(exc)}), 400
        for path in pdf_paths:
            artifacts.save(f"reports/{g.user['id']}/{path.name}", path)
        return jsonify(
            {
                "message": f"Saved {len(pdf_paths)} PDF report(s) to {output_dir}",
                "files": [str(path) for path in pdf_paths],
                "downloads": [
                    {
                        "name": path.name,
                        "url": url_for("download_weekly_report", filename=path.name),
                    }
                    for path in pdf_paths
                ],
            }
        )

    @app.get("/reports/download/<filename>")
    @coach_required
    def download_weekly_report(filename: str):
        if not filename.endswith(".pdf"):
            abort(404)
        output_dir = WEBAPP_DATA / "userspace" / g.user["id"] / "reports"
        if not artifacts.materialize(f"reports/{g.user['id']}/{filename}", output_dir / filename):
            abort(404)
        return send_from_directory(output_dir, filename, as_attachment=True)

    @app.get("/api/strength-logs")
    @login_required
    def api_strength_logs():
        if _is_player():
            profile = _player_profile()
            connection = _player_request()
            logs = _load_strength_logs(connection["coach_id"], athlete_id=profile["id"]) if profile else []
        else:
            logs = _load_strength_logs(g.user["id"])
        return jsonify({"logs": logs})

    @app.post("/api/training/log-lift")
    @coach_required
    def api_log_lift():
        payload = request.get_json(force=True) or {}
        athlete = (payload.get("athlete") or "").strip() or DEFAULT_ATHLETE_PLACEHOLDER
        athlete_id = _get_or_create_athlete(g.user["id"], athlete)
        try:
            storage.log_strength_workout(
                athlete_id,
                payload.get("date") or datetime.now().date().isoformat(),
                payload.get("exercise") or "exercise",
                float(payload.get("weight_kg") or 0),
                int(payload.get("reps") or 0),
                notes=payload.get("notes"),
            )
        except Exception as exc:  # pragma: no cover
            return jsonify({"error": str(exc)}), 400
        return jsonify({"message": "Set logged."})

    @app.post("/api/training/plan")
    @coach_required
    def api_training_plan():
        payload = request.get_json(force=True) or {}
        athlete_name = (payload.get("athlete") or "").strip()
        if not athlete_name:
            return jsonify({"error": "athlete is required"}), 400
        athlete_id = _lookup_athlete_id(g.user["id"], athlete_name)
        if athlete_id is None:
            return jsonify({"error": "Athlete not found."}), 404
        profile = _fetch_athlete_profile(g.user["id"], athlete_id)
        plan = storage.generate_workout(profile or {"id": athlete_id, "name": athlete_name})
        return jsonify({"plan": plan})

    @app.post("/api/forecast")
    @coach_required
    def api_forecast():
        payload = request.get_json(force=True) or {}
        athlete_name = (payload.get("athlete") or "").strip()
        metric = payload.get("metric") or "throw_distance"
        days = int(payload.get("days") or 14)
        if not athlete_name:
            return jsonify({"error": "athlete is required"}), 400
        athlete_id = _lookup_athlete_id(g.user["id"], athlete_name)
        if athlete_id is None:
            return jsonify({"error": "Athlete not found."}), 404
        _backfill_throw_logs(g.user["id"], athlete_name, athlete_id)
        forecast = storage.predict_trends(athlete_id, metric, days_ahead=days)
        profile = _fetch_athlete_profile(g.user["id"], athlete_id)
        return jsonify({"forecast": forecast, "profile": profile})

    @app.get("/api/athletes")
    @coach_required
    def api_athletes():
        athletes = _list_athletes(g.user["id"])
        return jsonify({"athletes": athletes})

    @app.get("/api/athletes/profiles")
    @coach_required
    def api_athlete_profiles():
        athletes = _list_athletes(g.user["id"], include_profile=True)
        return jsonify({"athletes": athletes})

    @app.post("/api/athletes/<int:athlete_id>/profile")
    @coach_required
    def api_update_athlete(athlete_id: int):
        payload = request.get_json(force=True) or {}
        benchmarks = {}
        if payload.get("bench_1rm_kg"):
            benchmarks["bench press"] = float(payload.get("bench_1rm_kg"))
        if payload.get("squat_1rm_kg"):
            benchmarks["back squat"] = float(payload.get("squat_1rm_kg"))
        try:
            team_id = None
            if payload.get("team_id"):
                try:
                    team_id = int(payload["team_id"])
                except Exception:
                    team_id = _lookup_team_id_by_name(g.user["id"], str(payload.get("team_id")))
            storage.update_athlete_profile(
                athlete_id,
                height_cm=_float_or_none(payload.get("height_cm")),
                weight_kg=_float_or_none(payload.get("weight_kg")),
                new_strength_benchmarks=benchmarks or None,
                notes=payload.get("notes"),
            )
            if team_id:
                _update_athlete_team(g.user["id"], athlete_id, team_id)
        except Exception as exc:  # pragma: no cover
            return jsonify({"error": str(exc)}), 400
        athlete = _fetch_athlete_profile(g.user["id"], athlete_id)
        return jsonify({"athlete": athlete})

    @app.post("/api/import/roster")
    @coach_required
    @require_role("head_coach")
    def api_import_roster():
        if "file" not in request.files:
            return jsonify({"error": "Missing CSV file"}), 400
        file = request.files["file"]
        rows = file.read().decode("utf-8").splitlines()
        summary = {"created": 0, "errors": []}
        reader = csv.DictReader(rows)
        required = {"first_name", "last_name"}
        if not required.issubset(set(reader.fieldnames or [])):
            return jsonify({"error": "CSV must include first_name,last_name columns"}), 400
        for index, row in enumerate(reader, start=2):
            try:
                name = f"{row.get('first_name','').strip()} {row.get('last_name','').strip()}".strip()
                if not name:
                    raise ValueError("Name missing")
                team_name = (row.get("team_name") or "Unassigned").strip() or "Unassigned"
                team_id = _get_or_create_team(g.user["id"], team_name)
                athlete_id = _get_or_create_athlete(g.user["id"], name, team_id)
                if team_id:
                    _update_athlete_team(g.user["id"], athlete_id, team_id)
                height = _float_or_none(row.get("height_cm"))
                weight = _float_or_none(row.get("weight_kg"))
                storage.update_athlete_profile(athlete_id, height_cm=height, weight_kg=weight)
                summary["created"] += 1
            except Exception as exc:
                summary["errors"].append({"row": index, "error": str(exc)})
        return jsonify(summary)

    @app.post("/api/import/sessions")
    @coach_required
    @require_role("head_coach")
    def api_import_sessions():
        if "file" not in request.files:
            return jsonify({"error": "Missing CSV file"}), 400
        file = request.files["file"]
        rows = file.read().decode("utf-8").splitlines()
        reader = csv.DictReader(rows)
        required = {"date", "athlete_name", "event"}
        if not required.issubset(set(reader.fieldnames or [])):
            return jsonify({"error": "CSV must include date, athlete_name, event"}), 400
        summary = {"created": 0, "errors": []}
        for index, row in enumerate(reader, start=2):
            try:
                athlete = (row.get("athlete_name") or DEFAULT_ATHLETE_PLACEHOLDER).strip()
                team_name = (row.get("team_name") or "Unassigned").strip() or "Unassigned"
                team_id = _get_or_create_team(g.user["id"], team_name)
                athlete_id = _get_or_create_athlete(g.user["id"], athlete, team_id)
                if team_id:
                    _update_athlete_team(g.user["id"], athlete_id, team_id)
                session_result = services.build_session_from_inputs(
                    date_text=row.get("date"),
                    best=row.get("best_distance") or row.get("best"),
                    throws=row.get("throws") or "",
                    rpe=row.get("rpe"),
                    notes=row.get("notes"),
                    tags=row.get("tags"),
                    duration_minutes=row.get("duration_minutes"),
                    athlete=athlete,
                    team=team_name,
                    event=row.get("event") or DEFAULT_EVENT,
                    implement_weight_kg=row.get("implement_weight_kg"),
                    technique=row.get("technique"),
                    fouls=row.get("fouls"),
                )
                session_payload = session_result.session.to_dict()
                session_payload["athlete"] = athlete
                session_payload["team"] = team_name
                session_payload["id"] = uuid.uuid4().hex
                session_payload["athlete_id"] = athlete_id
                session_payload["athlete_hash"] = uuid.uuid5(uuid.NAMESPACE_DNS, athlete).hex[:12]
                session_payload["team_id"] = team_id
                _append_session(g.user["id"], session_payload)
                summary["created"] += 1
            except Exception as exc:
                summary["errors"].append({"row": index, "error": str(exc)})
        return jsonify(summary)

    @app.get("/api/export/sessions")
    @coach_required
    def api_export_sessions():
        team = request.args.get("team")
        sessions = _load_sessions(g.user["id"])
        if team and team.lower() != "all":
            sessions = [s for s in sessions if (s.get("team") or "").lower() == team.lower()]
        output_dir = WEBAPP_DATA / "userspace" / g.user["id"] / "exports"
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"sessions_export_{datetime.utcnow().isoformat()}.csv"
        storage.export_sessions_csv(path, sessions)
        artifacts.save(f"exports/{g.user['id']}/{path.name}", path)
        return jsonify({"file": str(path)})

    @app.get("/api/teams")
    @login_required
    def api_teams():
        teams = [] if _is_player() else _list_teams(g.user["id"])
        return jsonify({"teams": teams})

    @app.post("/api/teams")
    @coach_required
    @require_role("head_coach")
    def api_create_team():
        payload = request.get_json(force=True) or {}
        name = (payload.get("name") or "").strip()
        if not name:
            return jsonify({"error": "Team name is required."}), 400
        team_id = _get_or_create_team(g.user["id"], name)
        return jsonify({"team": {"id": team_id, "name": name}})


def _load_sessions(user_id: str) -> list[dict[str, Any]]:
    with storage.workspace(_workspace_dir(user_id)):
        sessions = storage.load_sessions()
    # Fill required defaults for downstream analytics
    for record in sessions:
        record.setdefault("event", DEFAULT_EVENT)
        record.setdefault("team", "Unassigned")
        record.setdefault("id", uuid.uuid4().hex[:16])
        if record.get("best") is None:
            throws = record.get("throws") or []
            try:
                numeric = [float(v) for v in throws if v is not None]
                if numeric:
                    record["best"] = max(numeric)
            except Exception:
                pass
    return sessions


def _player_request() -> dict[str, Any] | None:
    if "player_request" not in g:
        g.player_request = coaching.player_request(g.user["id"])
    return g.player_request


def _player_profile() -> dict[str, Any] | None:
    if "player_profile" not in g:
        connection = _player_request()
        g.player_profile = (
            _fetch_athlete_profile(connection["coach_id"], connection["athlete_id"])
            if connection and connection["status"] == "approved" else None
        )
    return g.player_profile


def _visible_sessions() -> list[dict[str, Any]]:
    if not _is_player():
        return _load_sessions(g.user["id"])
    profile = _player_profile()
    if profile is None:
        return []
    sessions = _load_sessions(_player_request()["coach_id"])
    return [
        row for row in sessions
        if (
            str(row["athlete_id"]) == str(profile["id"])
            if row.get("athlete_id") is not None
            else (row.get("athlete") or "").strip() == profile["name"]
        )
    ]


def _visible_session(session_id: str) -> tuple[str, dict[str, Any]] | None:
    if not g.user:
        return None
    owner_id = g.user["id"]
    profile = None
    if _is_player():
        profile = _player_profile()
        if profile is None:
            return None
        owner_id = _player_request()["coach_id"]
    with storage.workspace(_workspace_dir(owner_id)):
        session = storage.get_session_by_id(session_id)
    if session is None:
        return None
    if profile is not None:
        athlete_id = session.get("athlete_id")
        linked = str(athlete_id) == str(profile["id"]) if athlete_id is not None else (
            (session.get("athlete") or "").strip() == profile["name"]
        )
        if not linked:
            return None
    return owner_id, session


def _player_analyses(*, limit: int | None = None) -> list[dict[str, Any]]:
    completed = sorted(
        (row for row in _visible_sessions() if str(row.get("biomechanics_status")).lower() == "complete"),
        key=lambda row: (row.get("biomechanics_timestamp") or "", row.get("date") or ""),
        reverse=True,
    )
    analyses = []
    for session in completed[:limit]:
        bundle = storage.read_session_biomechanics(session, include_metrics=False)
        comparison = bundle["comparison_report"]
        feedback = bundle["feedback"]
        cue = next(
            (item["feedback_text"] for item in feedback if isinstance(item, dict) and item.get("feedback_text")),
            "",
        ) if isinstance(feedback, list) else ""
        analyses.append({
            "session": session,
            "score": comparison.get("overall_score") if isinstance(comparison, dict) else None,
            "cue": cue,
        })
    return analyses


def _append_session(user_id: str, session: dict[str, Any], *, record_best_throw: bool = False) -> None:
    with storage.workspace(_workspace_dir(user_id)):
        storage.add_session(session, record_best_throw=record_best_throw)



def _delete_session(user_id: str, session_id: str) -> bool:
    with storage.workspace(_workspace_dir(user_id)):
        return storage.delete_session(session_id)


def _build_summary(sessions: list[dict[str, Any]], *, group: str, team: str = "all") -> dict[str, Any]:
    if team != "all":
        team_key = team.casefold()
        sessions = [
            row
            for row in sessions
            if (row.get("team") or "Unassigned").casefold() == team_key
        ]
    report = services.build_summary_report(sessions, group=group)
    rows = [
        {
            "scope": row.scope,
            "athlete": row.athlete,
            "event": row.event,
            "label": row.label,
            "sessions": row.sessions,
            "best": row.best_throw,
            "avgRpe": row.avg_rpe,
            "load": row.total_load,
            "throws": row.throw_volume,
            "acwrRolling": row.acwr_rolling,
            "acwrEwma": row.acwr_ewma,
            "monotony": row.monotony_7d,
            "strain": row.strain_7d,
            "risk": row.risk_flag,
            "marker": row.marker,
        }
        for row in report.rows
    ]
    rollup_rows = [
        {
            "scope": row.scope,
            "athlete": row.athlete,
            "event": row.event,
            "label": row.label,
            "sessions": row.sessions,
            "best": row.best_throw,
            "avgRpe": row.avg_rpe,
            "load": row.total_load,
            "throws": row.throw_volume,
            "acwrRolling": row.acwr_rolling,
            "acwrEwma": row.acwr_ewma,
            "monotony": row.monotony_7d,
            "strain": row.strain_7d,
            "risk": row.risk_flag,
            "marker": row.marker,
        }
        for row in report.rollup_rows
    ]
    personal_best = (
        None
        if report.personal_best is None
        else {"date": report.personal_best[0].isoformat(), "best": report.personal_best[1]}
    )
    personal_bests = [
        {"athlete": athlete, "event": event, "date": date.isoformat(), "best": best}
        for (athlete, event), (date, best) in report.personal_bests.items()
    ]
    high_risk = {
        f"{athlete}|{event}": [d.isoformat() for d in dates]
        for (athlete, event), dates in report.high_risk_dates.items()
    }
    totals = {
        "sessions": report.total_sessions,
        "throws": report.total_throws,
        "load": report.total_load,
        "averageRpe": report.average_rpe,
        "dateRange": {"start": report.date_range[0].isoformat(), "end": report.date_range[1].isoformat()}
        if report.date_range
        else None,
    }
    series = _build_series(sessions, group=group)
    table = services.render_summary_table(report)
    return {
        "summary": {
            "rows": rows,
            "rollupRows": rollup_rows,
            "totals": totals,
            "personalBests": personal_bests,
            "highRiskDates": high_risk,
        },
        "personalBest": personal_best,
        "series": series,
        "table": table,
    }


def _build_series(sessions: Iterable[dict[str, Any]], *, group: str) -> list[dict[str, Any]]:
    from ..analysis import (
        group_by_month,
        group_by_week,
        mean_best_by_group,
        median_best_by_group,
        total_throws_by_group,
    )

    series: list[dict[str, Any]] = []
    group_sessions = group_by_month if group.lower() == "month" else group_by_week
    groups = group_sessions(sessions)
    mean_map = mean_best_by_group(groups)
    median_map = median_best_by_group(groups)
    throws_map = total_throws_by_group(groups)
    for label in sorted(groups.keys()):
        series.append(
            {
                "label": label,
                "meanBest": mean_map.get(label, 0),
                "medianBest": median_map.get(label, 0),
                "throwVolume": throws_map.get(label, 0),
            }
        )
    return series



def _load_strength_logs(user_id: str, *, athlete_id: int | None = None) -> list[dict[str, Any]]:
    with storage.workspace(_workspace_dir(user_id)):
        athletes = {row["id"]: row["name"] for row in storage.records("athletes")}
        filters = {"athlete_id": athlete_id} if athlete_id is not None else {}
        logs = storage.records("strengthLogs", **filters)
    return [
        {
            "id": row["id"], "date": row["logged_at"], "exercise": row["exercise"],
            "load_kg": row.get("load_kg"), "reps": row.get("reps"), "notes": row.get("notes"),
            "athlete": athletes[row["athlete_id"]],
        }
        for row in sorted(logs, key=lambda row: row["logged_at"], reverse=True)
        if row["athlete_id"] in athletes
    ]


def _profile_fields(row: dict[str, Any]) -> dict[str, Any]:
    height, weight = row.get("height_cm"), row.get("weight_kg")
    benchmarks = row.get("strength_benchmarks")
    return {
        "height_cm": height, "weight_kg": weight,
        "bench_1rm_kg": _coerce_benchmark(benchmarks, "bench press"),
        "squat_1rm_kg": _coerce_benchmark(benchmarks, "back squat"),
        "bmi": _bmi(height, weight), "notes": row.get("notes"),
    }


def _list_athletes(user_id: str, *, include_profile: bool = False) -> list[dict[str, Any]]:
    _sync_athletes_from_sessions(user_id)
    with storage.workspace(_workspace_dir(user_id)):
        teams = {row["id"]: row["name"] for row in storage.records("teams")}
        rows = storage.records("athletes")
    athletes = []
    for row in sorted(rows, key=lambda row: row["name"]):
        team_id = row.get("team_id")
        entry = {"id": row["id"], "name": row["name"], "team_id": team_id,
                 "team": teams.get(team_id), "throwing_style": row.get("throwing_style")}
        if include_profile:
            entry.update(_profile_fields(row))
        athletes.append(entry)
    return athletes


def _fetch_athlete_profile(user_id: str, athlete_id: int) -> dict[str, Any] | None:
    with storage.workspace(_workspace_dir(user_id)):
        row = storage.record("athletes", athlete_id)
        if row is None:
            return None
        team_id = row.get("team_id")
        team = storage.record("teams", team_id) if team_id is not None else None
    return {
        "id": row["id"], "name": row["name"], "throwing_style": row.get("throwing_style"),
        "team_id": team_id, "team": team["name"] if team else None,
        **_profile_fields(row),
    }


def _coerce_benchmark(raw_json: Any, exercise: str) -> float | None:
    try:
        data = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    except Exception:
        return None
    return lookup_benchmark_value(data, exercise)


def _bmi(height_cm: Any, weight_kg: Any) -> float | None:
    try:
        if height_cm and weight_kg:
            h_m = float(height_cm) / 100.0
            if h_m > 0:
                return float(weight_kg) / (h_m * h_m)
    except Exception:
        return None
    return None



def _email_index(email: str) -> str:
    return f"accountEmails/{sha256(email.encode()).hexdigest()}"


def _get_user_by_email(email: str) -> dict[str, Any] | None:
    index = firestore.get_store().get(_email_index(email))
    return _get_user_by_id(index["id"]) if index else None


def _get_user_by_id(user_id: str) -> dict[str, Any] | None:
    user = firestore.get_store().get(f"accounts/{user_id}")
    return user if user and user.get("auth_provider") == "firebase" else None


def _start_user_session(user_id: str):
    flask_session.clear()
    flask_session.permanent = True
    flask_session.update(user_id=user_id, auth_provider="firebase")
    return redirect(url_for("dashboard"))


def _registration_identity(email: str, password: str) -> dict[str, str]:
    try:
        return firebase_auth.sign_up(email, password)
    except firebase_auth.AccountError as exc:
        if exc.code != "EMAIL_EXISTS":
            raise
        # A previous registration can create the Firebase identity before its profile is saved.
        try:
            return firebase_auth.sign_in(email, password)
        except firebase_auth.AccountError:
            raise exc from None


def _create_user(*, identity: dict[str, str], name: str, account_type: str) -> dict[str, Any] | None:
    user = {
        **identity, "name": name,
        "auth_provider": "firebase",
        "created_at": datetime.utcnow().isoformat(),
        "role": "player" if account_type == "player" else "head_coach",
    }

    def create(tx):
        path = f"accounts/{identity['id']}"
        if tx.get(path) is not None:
            return None
        tx.set(path, user)
        tx.set(_email_index(identity["email"]), {"id": identity["id"]})
        return user

    return firestore.get_store().atomic(create)


def _load_users() -> list[dict[str, Any]]:
    return firestore.get_store().list("accounts", auth_provider="firebase")


def _lookup_athlete_id(user_id: str, name: str) -> int | None:
    with storage.workspace(_workspace_dir(user_id)):
        return storage.lookup_id("athletes", name)


def _get_or_create_athlete(user_id: str, name: str, team_id: int | None = None) -> int:
    with storage.workspace(_workspace_dir(user_id)):
        return storage.named_record("athletes", name.strip(), team_id=team_id)


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value) if value not in (None, "", "null") else None
    except (TypeError, ValueError):
        return None


def _sync_athletes_from_sessions(user_id: str) -> None:
    """
    Ensure all athlete names present in session logs also exist in the Athletes table.
    This keeps dropdowns populated even for legacy data before profiles were created.
    """
    names = { (row.get("athlete") or "").strip() for row in _load_sessions(user_id) }
    names = {name for name in names if name}
    if not names:
        return
    for name in names:
        _get_or_create_athlete(user_id, name)


def _backfill_throw_logs(user_id: str, athlete_name: str, athlete_id: int) -> None:
    """
    For legacy data where throw distances were only stored in sessions.json,
    insert throw logs so forecasting has a proper time series.
    """
    sessions = [row for row in _load_sessions(user_id) if (row.get("athlete") or "").strip() == athlete_name]
    if not sessions:
        return
    existing_keys = {
        (str(row["logged_at"]).split("T")[0], row.get("event") or "", float(row["distance"]))
        for row in storage.records("throwLogs", athlete_id=athlete_id)
    }

    inserted = 0
    for session in sessions:
        date_key = (session.get("date") or "").strip()
        best = session.get("best")
        if best is None:
            throws_list = session.get("throws") or []
            try:
                throws_numeric = [float(v) for v in throws_list if v is not None]
                best = max(throws_numeric) if throws_numeric else None
            except Exception:
                best = None
        event = (session.get("event") or DEFAULT_EVENT).strip().lower() or DEFAULT_EVENT
        if not date_key or best is None:
            continue
        key = (date_key, event, float(best))
        if key in existing_keys:
            continue
        try:
            storage.log_throw_distance(athlete_id, date_key, event, float(best))
            inserted += 1
            existing_keys.add(key)
        except Exception:
            continue
    if inserted:
        # Refresh profile aggregates
        try:
            storage.update_athlete_profile(athlete_id)
        except Exception:
            pass



def _list_teams(user_id: str) -> list[dict[str, Any]]:
    _ensure_default_team(user_id)
    with storage.workspace(_workspace_dir(user_id)):
        rows = storage.records("teams")
    fields = ("id", "name", "program_name", "school_name", "color", "short_code")
    return [{field: row.get(field) for field in fields} for row in sorted(rows, key=lambda row: row["name"])]


def _get_or_create_team(user_id: str, name: str | None) -> int:
    with storage.workspace(_workspace_dir(user_id)):
        return storage.named_record("teams", (name or "").strip() or "Unassigned")


def _ensure_default_team(user_id: str) -> int:
    return _get_or_create_team(user_id, "Unassigned")


def _lookup_team_id_by_name(user_id: str, name: str) -> int | None:
    clean = (name or "").strip()
    if not clean:
        return None
    with storage.workspace(_workspace_dir(user_id)):
        return storage.lookup_id("teams", clean)


def _update_athlete_team(user_id: str, athlete_id: int, team_id: int) -> None:
    with storage.workspace(_workspace_dir(user_id)):
        storage.update_record("athletes", athlete_id, {"team_id": team_id})


# Convenience entry point for `flask run` style discovery
app = create_app()
