from __future__ import annotations

from datetime import date, timedelta

from javelin_tracker.models import exercise_matches_canonical, lookup_benchmark_value
from javelin_tracker.storage import (
    MIN_FORECAST_POINTS,
    MIN_FORECAST_SPAN_DAYS,
    get_daily_routine,
    log_strength_workout,
    log_throw_distance,
    named_record,
    update_athlete_profile,
    predict_trends,
)


def _create_athlete(name: str = "forecast-athlete") -> int:
    athlete_id = named_record("athletes", name)
    update_athlete_profile(athlete_id, height_cm=180.0, weight_kg=80.0)
    return athlete_id


def test_exercise_name_matching_is_case_insensitive():
    assert exercise_matches_canonical("Bench Press", "bench press")
    assert exercise_matches_canonical("SQUAT", "back squat")
    assert exercise_matches_canonical("barbell bench press", "bench press")
    assert not exercise_matches_canonical("front squat", "back squat")
    assert not exercise_matches_canonical("incline bench press", "bench press")
    assert lookup_benchmark_value({"Bench Press": 100, "Back Squat": 140}, "bench press") == 100.0


def test_predict_trends_blocks_short_history(tmp_path, monkeypatch):
    monkeypatch.setenv("THROWS_TRACKER_DATA_DIR", str(tmp_path))
    athlete_id = _create_athlete()

    log_throw_distance(athlete_id, "2024-01-01", "javelin", 60.0)
    log_throw_distance(athlete_id, "2024-01-08", "javelin", 90.0)

    result = predict_trends(athlete_id, "throw_distance", days_ahead=14)
    assert result["blocked"] is True
    assert result["eligible"] is False
    assert result["model"] == "insufficient"
    assert result["forecasts"] == []
    assert result["n_observations"] == 2
    assert result["min_observations"] == MIN_FORECAST_POINTS
    assert "5 unique days" in result["reason"]


def test_predict_trends_matches_mixed_case_lifts_and_requires_span(tmp_path, monkeypatch):
    monkeypatch.setenv("THROWS_TRACKER_DATA_DIR", str(tmp_path))
    athlete_id = _create_athlete("lift-athlete")

    for offset in range(5):
        log_strength_workout(athlete_id, f"2024-01-{offset + 1:02d}", "Bench Press", 80.0 + offset, 5)

    blocked = predict_trends(athlete_id, "bench_1rm", days_ahead=14)
    assert blocked["blocked"] is True
    assert blocked["n_observations"] == 5
    assert blocked["span_days"] < MIN_FORECAST_SPAN_DAYS

    start = date(2024, 2, 1)
    for offset in range(5):
        log_strength_workout(
            athlete_id,
            (start + timedelta(days=offset * 4)).isoformat(),
            "Bench Press",
            90.0 + offset,
            5,
        )

    allowed = predict_trends(athlete_id, "bench_1rm", days_ahead=14)
    assert allowed["blocked"] is False
    assert allowed["eligible"] is True
    assert allowed["forecasts"]
    last_actual_est = 94.0 * (1 + 5 / 30.0)
    projected = [value for _, value in allowed["forecasts"]]
    assert max(projected) <= last_actual_est * 1.11
    assert min(projected) >= last_actual_est * 0.89


def test_predict_trends_clamps_impossible_throw_projections(tmp_path, monkeypatch):
    monkeypatch.setenv("THROWS_TRACKER_DATA_DIR", str(tmp_path))
    athlete_id = _create_athlete("thrower")

    distances = [50.0, 51.0, 52.0, 53.0, 80.0]
    for offset, distance in enumerate(distances):
        log_throw_distance(
            athlete_id,
            (date(2024, 3, 1) + timedelta(days=offset * 7)).isoformat(),
            "javelin",
            distance,
        )

    result = predict_trends(athlete_id, "throw_distance", days_ahead=14)
    assert result["eligible"] is True
    projected = [value for _, value in result["forecasts"]]
    assert projected
    assert all(1.0 <= value <= 120.0 for value in projected)
    # Without the relative cap, a late jump like 53→80m would extrapolate
    # well past world-class marks over a 14-day horizon.
    assert max(projected) <= 95.0


def test_daily_routine_reads_mixed_case_bench_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("THROWS_TRACKER_DATA_DIR", str(tmp_path))
    athlete_id = _create_athlete("bench-athlete")

    log_strength_workout(athlete_id, "2024-01-01", "Bench Press", 100.0, 5)
    routine = get_daily_routine(athlete_id)
    bench = next(item for item in routine if item["name"] == "bench press")
    assert bench.get("target_weight_kg", 0) > 0
