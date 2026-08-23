from __future__ import annotations


def test_pose_landmark_mapping_is_complete_and_consistent() -> None:
    from javelin_tracker.biomechanics.pose_landmarks import (
        POSE_LANDMARK_COUNT,
        POSE_LANDMARK_NAMES_BY_INDEX,
        POSE_LANDMARKS,
        SKELETON_EDGES_IDX,
    )

    assert len(POSE_LANDMARKS) == POSE_LANDMARK_COUNT
    assert set(POSE_LANDMARKS.values()) == set(range(POSE_LANDMARK_COUNT))
    assert len(POSE_LANDMARK_NAMES_BY_INDEX) == POSE_LANDMARK_COUNT

    for idx, name in enumerate(POSE_LANDMARK_NAMES_BY_INDEX):
        assert POSE_LANDMARKS[name] == idx

    for a, b in SKELETON_EDGES_IDX:
        assert 0 <= int(a) < POSE_LANDMARK_COUNT
        assert 0 <= int(b) < POSE_LANDMARK_COUNT

