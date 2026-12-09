from __future__ import annotations

from io import BytesIO
import json
import re

import pytest

from javelin_tracker import storage
from javelin_tracker.webapp import coaching, create_app, routes_biomechanics


PASSWORD = "test-passphrase"


@pytest.fixture
def app(monkeypatch, tmp_path):
    from javelin_tracker import webapp

    monkeypatch.setattr(webapp, "WEBAPP_DATA", tmp_path / "webapp")
    monkeypatch.setattr(routes_biomechanics, "BIOMECH_DIR", tmp_path / "biomechanics")
    monkeypatch.setattr(routes_biomechanics, "VIDEO_DIR", routes_biomechanics.BIOMECH_DIR / "videos")
    app = create_app()
    app.config.update(TESTING=True, SESSION_COOKIE_SECURE=False)
    return app


def _register(client, name, email, account_type):
    response = client.post("/register?account_type=coach", data={
        "name": name, "email": email, "password": PASSWORD, "account_type": account_type,
    })
    assert response.status_code == 302
    with client.session_transaction() as session:
        return session["user_id"]


def _token(client, page):
    response = client.get(page)
    assert response.status_code == 200
    match = re.search(rb'name="csrf_token" value="([^"]+)"', response.data)
    assert match is not None
    return match[1].decode()


def _request(player, email):
    return player.post("/player/coach-request", data={
        "coach_email": email, "csrf_token": _token(player, "/dashboard"),
    }, follow_redirects=True)


def _review(client, request_id, decision, profile="", roster_name=""):
    return client.post(f"/coach/player-requests/{request_id}", data={
        "decision": decision, "profile": profile, "roster_name": roster_name,
        "csrf_token": _token(client, "/coach/player-requests"),
    }, follow_redirects=True)


def _log(client, athlete, best):
    response = client.post("/api/sessions", json={
        "athlete": athlete, "date": "2026-11-20", "event": "javelin",
        "throws": [best], "rpe": 6, "duration_minutes": 30,
    })
    assert response.status_code == 200
    return response.get_json()["session"]


def _save_analysis(tmp_path, coach_id, session_id, score, cue):
    artifacts = tmp_path / "analyses" / session_id
    artifacts.mkdir(parents=True)
    metrics = artifacts / "metrics.json"
    metrics.write_text(json.dumps({"test_metric": score}), encoding="utf-8")
    (artifacts / "comparison_report.json").write_text(json.dumps({"overall_score": score}), encoding="utf-8")
    (artifacts / "feedback.json").write_text(json.dumps([{"feedback_text": cue}]), encoding="utf-8")
    sessions_file = tmp_path / "webapp" / "userspace" / coach_id / "sessions.json"
    storage.update_session_by_id(session_id, {
        "biomechanics_status": "complete",
        "biomechanics_result_path": str(metrics),
    }, sessions_file=sessions_file)


def test_approved_player_shares_only_the_selected_profiles_records(app, tmp_path):
    coach, player, second_coach = app.test_client(), app.test_client(), app.test_client()
    coach_id = _register(coach, "Jordan Coach", "coach@example.test", "coach")
    player_id = _register(player, "Taylor Player", "player@example.test", "player")
    second_coach_id = _register(second_coach, "Other Coach", "other@example.test", "coach")

    assigned = _log(coach, "Taylor Rivera", 64.9)
    teammate = _log(coach, "Other athlete", 81.0)
    elsewhere = _log(second_coach, "Taylor Rivera", 91.0)
    assert coach.post(f"/api/athletes/{assigned['athlete_id']}/profile", json={
        "height_cm": 181.5, "weight_kg": 78,
    }).status_code == 200
    for name in ("Taylor Rivera", "Other athlete"):
        assert coach.post("/api/training/log-lift", json={
            "athlete": name, "exercise": "Squat", "weight_kg": 80, "reps": 5,
        }).status_code == 200

    # Records logged before roster IDs were introduced still belong to the selected profile.
    sessions_file = tmp_path / "webapp" / "userspace" / coach_id / "sessions.json"
    with storage.workspace(sessions_file.parent):
        records = storage.load_sessions()
    del records[0]["athlete_id"]
    storage.save_sessions(records, sessions_file=sessions_file)
    _save_analysis(tmp_path, coach_id, assigned["id"], 84, "Keep your lead arm steady.")
    _save_analysis(tmp_path, coach_id, teammate["id"], 93, "Teammate technique detail.")
    _save_analysis(tmp_path, second_coach_id, elsewhere["id"], 99, "Other workspace technique detail.")

    assert player.post("/player/coach-request", data={"coach_email": "coach@example.test"}).status_code == 400
    assert b"Waiting for approval" in _request(player, "Coach@Example.Test").data
    assert player.get("/api/sessions").json == {"sessions": []}
    assert player.get(f"/sessions/{assigned['id']}").status_code == 404
    assert b"Keep your lead arm steady" not in player.get("/player/performance").data

    request_record = coaching.player_request(player_id)
    request_id = request_record["id"]
    assert b"Taylor Player" in coach.get("/coach/player-requests").data
    assert b"Taylor Player" not in second_coach.get("/coach/player-requests").data
    with second_coach.session_transaction() as session:
        unrelated_token = session["coaching_csrf"]
    wrong_coach = second_coach.post(f"/coach/player-requests/{request_id}", data={
        "decision": "approve", "profile": str(elsewhere["athlete_id"]), "csrf_token": unrelated_token,
    }, follow_redirects=True)
    assert b"This request is no longer pending" in wrong_coach.data
    assert coaching.player_request(player_id)["status"] == "pending"
    assert b"Player added to your roster" in _review(coach, request_id, "approve", str(assigned["athlete_id"])).data

    assert {row["id"] for row in player.get("/api/sessions").json["sessions"]} == {assigned["id"]}
    assert player.get("/api/summary").json["personalBest"]["best"] == 64.9
    assert player.get("/api/summary").json["summary"]["totals"]["sessions"] == 1
    assert [row["athlete"] for row in player.get("/api/strength-logs").json["logs"]] == ["Taylor Rivera"]
    dashboard = player.get("/dashboard").data
    assert b"Jordan Coach" in dashboard
    assert b"181.5 cm" in dashboard
    assert b"Keep your lead arm steady" in dashboard
    analysis_page = player.get("/player/performance").data
    assert b"Comparison score 84.0" in analysis_page
    assert f"/sessions/{assigned['id']}#session-analysis".encode() in analysis_page
    assert b"Teammate technique detail" not in analysis_page
    assert b"Other workspace technique detail" not in analysis_page
    assert b"64.90 m" in player.get("/logs").data
    assert player.get(f"/sessions/{assigned['id']}").status_code == 200
    assert player.get(f"/sessions/{teammate['id']}").status_code == 404
    assert player.get(f"/sessions/{elsewhere['id']}").status_code == 404
    assert player.get(f"/api/sessions/{teammate['id']}/biomechanics").status_code == 404
    assert player.get(f"/api/sessions/{assigned['id']}/biomechanics").json["metrics"] == {"test_metric": 84}
    assert player.post("/api/sessions", json={"athlete": "Taylor Rivera"}).status_code == 403
    assert player.get("/api/athletes/profiles").status_code == 403
    assert player.get("/sessions").status_code == 403

    for session in (assigned, teammate):
        video = routes_biomechanics.VIDEO_DIR / session["id"] / "raw.mp4"
        video.parent.mkdir(parents=True)
        video.write_bytes(b"test clip")
    own_video = f"/api/sessions/{assigned['id']}/biomechanics/video"
    other_video = f"/api/sessions/{teammate['id']}/biomechanics/video"
    assert player.get(own_video).status_code == 200
    assert player.get(other_video).status_code == 404
    assert second_coach.get(own_video).status_code == 404
    assert app.test_client().get(own_video).status_code == 401
    assert player.post(f"/api/sessions/{assigned['id']}/upload-video").status_code == 403

    later = _log(coach, "Taylor Rivera", 66.0)
    assert {row["id"] for row in player.get("/api/sessions").json["sessions"]} == {assigned["id"], later["id"]}
    assert {row["id"] for row in coach.get("/api/sessions").json["sessions"]} == {
        assigned["id"], teammate["id"], later["id"],
    }


def test_requests_can_be_declined_or_created_without_linking_another_players_profile(app, tmp_path):
    coach, player, second_player = app.test_client(), app.test_client(), app.test_client()
    _register(coach, "Jordan Coach", "coach@example.test", "coach")
    player_id = _register(player, "Taylor Player", "player@example.test", "player")
    second_id = _register(second_player, "Other Player", "other@example.test", "player")

    assert b"Enter the email address your coach uses" in _request(player, "other@example.test").data
    assert b"Waiting for approval" in _request(player, "coach@example.test").data
    first_request = coaching.player_request(player_id)
    assert b"Request declined" in _review(coach, first_request["id"], "decline").data
    assert b"declined your last request" in player.get("/dashboard").data

    assert b"Waiting for approval" in _request(player, "coach@example.test").data
    pending = coaching.player_request(player_id)
    assert pending["id"] != first_request["id"]
    repeat = player.post("/player/coach-request", data={
        "coach_email": "coach@example.test", "csrf_token": _token(player, "/dashboard"),
    }, follow_redirects=True)
    assert b"already have a pending request" in repeat.data
    assert b"Player added to your roster" in _review(coach, pending["id"], "approve", "new", "Taylor Player").data
    assert b"Approved" in player.get("/dashboard").data

    assert b"Waiting for approval" in _request(second_player, "coach@example.test").data
    other_request = coaching.player_request(second_id)
    linked = coaching.player_request(player_id)
    assert b"already connected" in _review(coach, other_request["id"], "approve", str(linked["athlete_id"])).data
    assert coaching.player_request(second_id)["status"] == "pending"
    cancelled = second_player.post(f"/player/coach-request/{other_request['id']}/cancel", data={
        "csrf_token": _token(second_player, "/dashboard"),
    }, follow_redirects=True)
    assert b"Request cancelled" in cancelled.data
    assert coaching.player_request(second_id)["status"] == "cancelled"

    player.post("/logout")
    wrong = player.post("/login", data={
        "email": "player@example.test", "password": PASSWORD, "account_type": "coach",
    })
    assert b"Check your account type" in wrong.data
    with player.session_transaction() as session:
        assert "user_id" not in session
    login = player.post("/login", data={
        "email": "player@example.test", "password": PASSWORD, "account_type": "player",
    }, follow_redirects=True)
    assert b"Player dashboard" in login.data


def test_video_upload_uses_the_workspace_sessions_file(app, monkeypatch, tmp_path):
    coach = app.test_client()
    coach_id = _register(coach, "Jordan Coach", "coach@example.test", "coach")
    session = _log(coach, "Taylor Rivera", 64.9)

    class InlineExecutor:
        def submit(self, fn, *args):
            fn(*args)

    def complete_job(job_id, session_id, video, sessions_file):
        assert sessions_file == tmp_path / "webapp" / "userspace" / coach_id / "sessions.json"
        assert video.is_file()
        metrics_path = tmp_path / "metrics.json"
        metrics_path.write_text('{"mark":64.9}', encoding="utf-8")
        routes_biomechanics._update_session_biomechanics(
            session_id, sessions_file=sessions_file, patch={
                "biomechanics_status": "complete",
                "biomechanics_result_path": str(metrics_path),
            },
        )
        routes_biomechanics._update_job(job_id, "complete", 100, session_id=session_id)

    monkeypatch.setattr(routes_biomechanics, "EXECUTOR", InlineExecutor())
    monkeypatch.setattr(routes_biomechanics, "_process_video_job", complete_job)
    upload = coach.post(f"/api/sessions/{session['id']}/upload-video", data={
        "file": (BytesIO(b"test video"), "throw.mp4"),
    })
    assert upload.status_code == 200
    job_id = upload.json["video_id"]
    path = f"/api/sessions/{session['id']}/biomechanics"
    assert coach.get(f"{path}/progress?job_id={job_id}").json["status"] == "complete"
    assert coach.get(path).json["metrics"] == {"mark": 64.9}


def test_players_browse_coach_profiles_and_can_only_connect_to_one(app, tmp_path):
    coach, second_coach, player, other_player = [app.test_client() for _ in range(4)]
    coach_id = _register(coach, "Jordan Coach", "coach@example.test", "coach")
    second_coach_id = _register(second_coach, "Other Coach", "other@example.test", "coach")
    player_id = _register(player, "Taylor Player", "player@example.test", "player")
    other_player_id = _register(other_player, "Another Player", "another@example.test", "player")
    profile_url = f"/coaches/{coach_id}"
    assert app.test_client().get("/coaches").status_code == 302
    assert player.get("/coach/profile").status_code == 403
    assert player.get(f"/coaches/{other_player_id}").status_code == 404

    original = player.get("/coaches").data
    assert b"Jordan Coach" in original
    assert b"Other Coach" in original
    assert b"Another Player" not in original
    assert b"coach@example.test" not in original
    assert b"other@example.test" not in original

    token = _token(coach, "/coach/profile")
    draft = {
        "csrf_token": token,
        "display_name": "Coach L. Morgan",
        "organization": "North Track Club",
        "location": "Pune",
        "specialties": "Javelin and discus",
        "experience": "Seven seasons of collegiate coaching",
        "bio": "I work with new and returning throwers.",
        "contact_email": "javelin+coach@northtrack.example.test",
        "accepting_requests": "1",
    }
    invalid = coach.post("/coach/profile", data={**draft, "display_name": ""})
    assert invalid.status_code == 422
    assert b"Enter the name players should see" in invalid.data
    invalid_email = coach.post("/coach/profile", data={**draft, "contact_email": "coach@"})
    assert invalid_email.status_code == 422
    assert b"Enter a valid email address" in invalid_email.data
    assert coach.post("/coach/profile", data=draft, follow_redirects=True).status_code == 200
    search = player.get("/coaches?q=PUNE").data
    contact_link = b'href="mailto:javelin%2Bcoach@northtrack.example.test">javelin+coach@northtrack.example.test</a>'
    assert b"Coach L. Morgan" in search
    assert contact_link in search
    assert b"coach@example.test" not in search
    assert b"Other Coach" not in search
    details = player.get(profile_url).data
    assert b"Javelin and discus" in details
    assert b"Seven seasons of collegiate coaching" in details
    assert b"I work with new and returning throwers." in details
    assert contact_link in details
    assert b"coach@example.test" not in details
    assert second_coach.get(profile_url).status_code == 404

    player_token = _token(player, profile_url)
    request_data = {"coach_id": coach_id, "csrf_token": player_token}
    assert b"Request pending" in player.post("/player/coach-request", data=request_data, follow_redirects=True).data
    competing = {"coach_id": second_coach_id, "csrf_token": player_token}
    assert b"already have a pending request" in player.post("/player/coach-request", data=competing, follow_redirects=True).data

    pending = coaching.player_request(player_id)
    assert b"Player added to your roster" in _review(coach, pending["id"], "approve", "new", "Taylor Player").data
    assert b"already have a pending request or an approved coach" in player.post(
        "/player/coach-request", data=competing, follow_redirects=True
    ).data
    assert coaching.player_request(player_id)["coach_id"] == coach_id
    assert b"Coach L. Morgan" in player.get("/dashboard").data

    assert coach.post("/coach/profile", data={**draft, "accepting_requests": ""}).status_code == 302
    assert b"Coach L. Morgan" not in other_player.get("/coaches").data
    assert other_player.get(profile_url).status_code == 404
    assert b"paused new connection requests" in _request(other_player, "coach@example.test").data
    assert b"Connected" in player.get(profile_url).data

    assert coach.post("/coach/profile", data={**draft, "contact_email": ""}).status_code == 302
    directory = other_player.get("/coaches").data
    assert b"Coach L. Morgan" in directory
    assert b"javelin+coach@northtrack.example.test" not in directory


def test_multiple_coaches_and_players_can_sign_in_to_separate_workspaces(app):
    workspaces = []
    for suffix, mark in (("first", 52.0), ("second", 63.0)):
        coach, player = app.test_client(), app.test_client()
        coach_email = f"coach-{suffix}@example.test"
        player_email = f"player-{suffix}@example.test"
        player_name = f"Player {suffix}"
        _register(coach, f"Coach {suffix}", coach_email, "coach")
        player_id = _register(player, player_name, player_email, "player")
        session = _log(coach, "Taylor Rivera", mark)
        assert _request(player, coach_email).status_code == 200
        pending = coaching.player_request(player_id)
        assert pending["status"] == "pending"
        assert b"Waiting for approval" in player.get("/dashboard").data
        assert b"Player added to your roster" in _review(
            coach, pending["id"], "approve", str(session["athlete_id"])
        ).data

        for client, email, role in ((coach, coach_email, "coach"), (player, player_email, "player")):
            assert client.post("/logout").status_code == 302
            assert client.post("/login", data={
                "email": email, "password": PASSWORD, "account_type": role,
            }).status_code == 302
        workspaces.append((coach, player, player_name, session["id"]))

    for index, (coach, player, player_name, session_id) in enumerate(workspaces):
        _, _, other_player, other_session_id = workspaces[1 - index]
        requests = coach.get("/coach/player-requests").data.decode()
        assert player_name in requests and other_player not in requests
        assert b'connection-status">Approved</span>' in player.get("/dashboard").data
        for client in (coach, player):
            sessions = client.get("/api/sessions").json["sessions"]
            assert [session["id"] for session in sessions] == [session_id]
            assert client.get(f"/sessions/{other_session_id}").status_code == 404
