from __future__ import annotations

import pytest

from javelin_tracker import storage


def test_load_sessions_migrates_legacy_records(monkeypatch, tmp_path):

    legacy_rows = [
        {
            "date": "2024-01-01",
            "best": 60.0,
            "throws": [59.5, 60.0],
            "rpe": 5,
            "duration_minutes": 30,
            "athlete": "alpha",
        }
    ]
    storage.save_sessions(legacy_rows)

    sessions = storage.load_sessions()
    assert sessions, "Expected migration to load legacy rows"
    migrated = sessions[0]
    assert migrated["event"] == "javelin"
    assert migrated["schema_version"] >= 2
    assert migrated["load"] == pytest.approx(150.0)
