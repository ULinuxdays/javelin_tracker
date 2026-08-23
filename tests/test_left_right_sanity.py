import pytest

from javelin_tracker.biomechanics.pose_landmarks import POSE_LANDMARKS
from javelin_tracker.biomechanics.utils.left_right import apply_named_left_right_swaps, left_right_swap_decisions


def _blank_landmarks(conf: float = 0.0) -> list[tuple[float, float, float, float]]:
    return [(0.0, 0.0, 0.0, float(conf)) for _ in range(33)]


def test_left_right_swap_decisions_recommends_swap_when_confident():
    width = 100
    height = 100
    left_wrist = POSE_LANDMARKS["left_wrist"]
    right_wrist = POSE_LANDMARKS["right_wrist"]

    prev = _blank_landmarks()
    cur = _blank_landmarks()

    prev[left_wrist] = (0.2, 0.5, 0.0, 1.0)
    prev[right_wrist] = (0.8, 0.5, 0.0, 1.0)
    cur[left_wrist] = (0.8, 0.5, 0.0, 1.0)
    cur[right_wrist] = (0.2, 0.5, 0.0, 1.0)

    decisions = left_right_swap_decisions(
        cur,
        prev,
        width=width,
        height=height,
        pairs={"wrists": (left_wrist, right_wrist)},
        min_improvement_px=10.0,
        min_confidence=0.35,
    )
    assert decisions["swaps"] == ["wrists"]
    assert decisions["uncertain"] == []

    applied = apply_named_left_right_swaps(cur, pairs_to_swap=decisions["swaps"], pairs={"wrists": (left_wrist, right_wrist)})
    assert applied == 1
    assert cur[left_wrist][0] == pytest.approx(0.2)
    assert cur[right_wrist][0] == pytest.approx(0.8)


def test_left_right_swap_decisions_marks_uncertain_when_low_confidence():
    width = 100
    height = 100
    left_wrist = POSE_LANDMARKS["left_wrist"]
    right_wrist = POSE_LANDMARKS["right_wrist"]

    prev = _blank_landmarks()
    cur = _blank_landmarks()

    prev[left_wrist] = (0.2, 0.5, 0.0, 1.0)
    prev[right_wrist] = (0.8, 0.5, 0.0, 1.0)
    # Current is swapped, but confidence is too low to auto-correct.
    cur[left_wrist] = (0.8, 0.5, 0.0, 0.1)
    cur[right_wrist] = (0.2, 0.5, 0.0, 1.0)

    decisions = left_right_swap_decisions(
        cur,
        prev,
        width=width,
        height=height,
        pairs={"wrists": (left_wrist, right_wrist)},
        min_improvement_px=10.0,
        min_confidence=0.35,
    )
    assert decisions["swaps"] == []
    assert decisions["uncertain"] == ["wrists"]

