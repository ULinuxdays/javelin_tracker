"""Authoritative pose landmark mapping for the biomechanics pipeline.

This module is the single source of truth for:
- MediaPipe Pose landmark name -> index mapping (33 landmarks).
- Javelin-specific joint groups and skeleton edges.

All code that indexes into pose landmark arrays must reference indices through
this module (never hardcode integers like 11/12/etc in multiple places).
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

try:  # Optional dependency
    import mediapipe as mp  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    mp = None  # type: ignore[assignment]


POSE_LANDMARK_COUNT = 33

# MediaPipe Pose Landmarker index mapping (0..32).
# Source: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
POSE_LANDMARKS: Dict[str, int] = {
    "nose": 0,
    "left_eye_inner": 1,
    "left_eye": 2,
    "left_eye_outer": 3,
    "right_eye_inner": 4,
    "right_eye": 5,
    "right_eye_outer": 6,
    "left_ear": 7,
    "right_ear": 8,
    "mouth_left": 9,
    "mouth_right": 10,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_pinky": 17,
    "right_pinky": 18,
    "left_index": 19,
    "right_index": 20,
    "left_thumb": 21,
    "right_thumb": 22,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}


POSE_LANDMARK_NAMES_BY_INDEX: Tuple[str, ...] = tuple(
    name for name, _idx in sorted(POSE_LANDMARKS.items(), key=lambda kv: kv[1])
)


def pose_index(name: str) -> int:
    """Return the landmark index for the given semantic name."""
    return int(POSE_LANDMARKS[name])


@dataclass(frozen=True)
class JointPair:
    left: str
    right: str

    @property
    def indices(self) -> Tuple[int, int]:
        return pose_index(self.left), pose_index(self.right)


JAVELIN_JOINT_PAIRS: Mapping[str, JointPair] = {
    "shoulders": JointPair("left_shoulder", "right_shoulder"),
    "elbows": JointPair("left_elbow", "right_elbow"),
    "wrists": JointPair("left_wrist", "right_wrist"),
    "hips": JointPair("left_hip", "right_hip"),
    "knees": JointPair("left_knee", "right_knee"),
    "ankles": JointPair("left_ankle", "right_ankle"),
}

# Key joints used for kinematics and metrics. Includes all joint pairs.
# NOTE: Previously excluded ankles for "backwards compatibility", but this
# caused inconsistency with DISTAL_JOINTS and SYMMETRIC_LR_PAIRS which DO
# include ankles. Now includes all joints for consistency. Code that doesn't
# need ankles can simply not access the "ankles" key.
JAVELIN_KEY_JOINTS: Dict[str, Tuple[int, int]] = {
    name: pair.indices
    for name, pair in JAVELIN_JOINT_PAIRS.items()
}

# Symmetric L/R swap correction pairs.
SYMMETRIC_LR_PAIRS: Tuple[Tuple[str, str], ...] = tuple(
    (pair.left, pair.right) for pair in JAVELIN_JOINT_PAIRS.values()
)
SYMMETRIC_LR_PAIRS_IDX: Tuple[Tuple[int, int], ...] = tuple(
    (pose_index(left), pose_index(right)) for left, right in SYMMETRIC_LR_PAIRS
)


DISTAL_JOINTS: Tuple[str, ...] = (
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_ankle",
    "right_ankle",
)
DISTAL_JOINTS_IDX: Tuple[int, ...] = tuple(pose_index(name) for name in DISTAL_JOINTS)


# Skeleton edges used for overlay and bone-length sanity checks.
# Represented by names to avoid duplicating numeric indices.
SKELETON_EDGES: Tuple[Tuple[str, str], ...] = (
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)
SKELETON_EDGES_IDX: Tuple[Tuple[int, int], ...] = tuple(
    (pose_index(a), pose_index(b)) for a, b in SKELETON_EDGES
)


def _has_mediapipe_solutions() -> bool:
    if mp is None:
        return False
    try:
        solutions = getattr(mp, "solutions", None)
        return bool(solutions and getattr(solutions, "holistic", None))
    except Exception:
        return False


def _strict_validation_enabled() -> bool:
    raw = os.getenv("THROWS_TRACKER_STRICT_LANDMARK_MAPPING")
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def validate_pose_landmark_mapping(*, strict: bool | None = None) -> None:
    """Validate the mapping against internal invariants (and MediaPipe if available).

    This should be called at import/startup so any landmark-index drift is
    caught immediately and does not manifest as mis-attached anchors.
    """
    # Internal invariants.
    if len(POSE_LANDMARKS) != POSE_LANDMARK_COUNT:
        raise RuntimeError(
            f"POSE_LANDMARKS must define {POSE_LANDMARK_COUNT} landmarks, got {len(POSE_LANDMARKS)}."
        )
    indices = list(POSE_LANDMARKS.values())
    if len(set(indices)) != len(indices):
        raise RuntimeError("POSE_LANDMARKS contains duplicate indices.")
    if min(indices) != 0 or max(indices) != POSE_LANDMARK_COUNT - 1:
        raise RuntimeError(
            "POSE_LANDMARKS indices must cover the full range "
            f"0..{POSE_LANDMARK_COUNT - 1} (got min={min(indices)}, max={max(indices)})."
        )
    if len(POSE_LANDMARK_NAMES_BY_INDEX) != POSE_LANDMARK_COUNT:
        raise RuntimeError("POSE_LANDMARK_NAMES_BY_INDEX must be length 33.")

    # Optional validation against mediapipe.solutions enum values (when present).
    if not _has_mediapipe_solutions():  # pragma: no cover - optional dependency
        return

    enabled = _strict_validation_enabled() if strict is None else bool(strict)
    pose_enum = mp.solutions.holistic.PoseLandmark  # type: ignore[union-attr]
    mismatches: list[str] = []

    for name, idx in POSE_LANDMARKS.items():
        enum_name = name.upper()
        try:
            expected = int(getattr(pose_enum, enum_name).value)
        except Exception:
            # Some names don't exist in holistic enum depending on version.
            continue
        if int(expected) != int(idx):
            mismatches.append(f"{name}={idx} (expected {expected})")

    if mismatches:
        msg = (
            "MediaPipe PoseLandmark indices do not match this project's mapping. "
            "Update `javelin_tracker/biomechanics/pose_landmarks.py`.\n"
            + "\n".join(mismatches)
        )
        if enabled:
            raise RuntimeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)


# Validate at import to fail fast on mapping drift.
validate_pose_landmark_mapping()


__all__ = [
    "POSE_LANDMARK_COUNT",
    "POSE_LANDMARKS",
    "POSE_LANDMARK_NAMES_BY_INDEX",
    "pose_index",
    "JAVELIN_JOINT_PAIRS",
    "JAVELIN_KEY_JOINTS",
    "SYMMETRIC_LR_PAIRS",
    "SYMMETRIC_LR_PAIRS_IDX",
    "DISTAL_JOINTS",
    "DISTAL_JOINTS_IDX",
    "SKELETON_EDGES",
    "SKELETON_EDGES_IDX",
    "validate_pose_landmark_mapping",
]

