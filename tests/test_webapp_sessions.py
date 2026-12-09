from javelin_tracker.env import LEGACY_PREFIX, PRIMARY_PREFIX
from javelin_tracker.webapp import create_app


def test_log_session_with_throws_and_blank_optional_fields(monkeypatch, tmp_path):
    from javelin_tracker import webapp

    monkeypatch.setattr(webapp, "WEBAPP_DATA", tmp_path)
    for prefix in (PRIMARY_PREFIX, LEGACY_PREFIX):
        for setting in ("DATA_DIR", "DB_FILE", "SESSIONS_FILE"):
            monkeypatch.setenv(f"{prefix}{setting}", str(tmp_path))

    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()
    response = client.post(
        "/register",
        data={
            "name": "Test Coach",
            "email": "coach@example.test",
            "password": "test-passphrase",
        },
    )
    assert response.status_code == 302

    dashboard = client.get("/dashboard")
    assert dashboard.status_code == 200
    assert client.get("/api/sessions").get_json() == {"sessions": []}
    assert client.get("/api/athletes").get_json() == {"athletes": []}

    unknown = {"athlete": "Unknown athlete"}
    assert client.post("/api/training/plan", json=unknown).status_code == 404
    assert client.post("/api/forecast", json=unknown).status_code == 404
    assert client.get("/api/athletes").get_json() == {"athletes": []}

    response = client.post(
        "/api/sessions",
        json={
            "athlete": "Taylor Rivera",
            "event": "javelin",
            "date": "2026-01-05",
            "best": "",
            "throws": "62.3, 62.7, 64.9",
            "rpe": "7",
            "duration_minutes": "",
            "implement_weight_kg": "",
            "fouls": "",
        },
    )

    assert response.status_code == 200
    session = response.get_json()["session"]
    assert session["best"] == 64.9
    assert session["throws"] == [62.3, 62.7, 64.9]
    assert client.get("/api/sessions").get_json()["sessions"][0]["id"] == session["id"]


def test_created_team_is_returned_with_the_assigned_athlete():
    client = create_app().test_client()
    registration = client.post("/register", data={
        "name": "Test Coach", "email": "coach@example.test", "password": "test-passphrase",
    })
    assert registration.status_code == 302

    created = client.post("/api/teams", json={"name": "Men’s Javelin"})
    assert created.status_code == 200
    team = created.get_json()["team"]
    logged = client.post("/api/sessions", json={
        "athlete": "Taylor Rivera", "event": "javelin", "date": "2026-01-05", "throws": [62.3],
    })
    assert logged.status_code == 200
    athlete_id = logged.get_json()["session"]["athlete_id"]

    updated = client.post(f"/api/athletes/{athlete_id}/profile", json={"team_id": str(team["id"])})
    assert updated.status_code == 200
    athlete = updated.get_json()["athlete"]
    assert athlete["team_id"] == team["id"]
    assert athlete["team"] == team["name"]
