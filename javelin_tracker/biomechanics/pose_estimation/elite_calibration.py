"""Elite throw calibration profiles.

This module analyzes landmarks extracted from elite javelin throws
to create reference profiles for improving tracking accuracy.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# MediaPipe pose landmark indices
LANDMARK_NAMES = {
    0: "nose",
    1: "left_eye_inner",
    2: "left_eye",
    3: "left_eye_outer",
    4: "right_eye_inner",
    5: "right_eye",
    6: "right_eye_outer",
    7: "left_ear",
    8: "right_ear",
    9: "mouth_left",
    10: "mouth_right",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    17: "left_pinky",
    18: "right_pinky",
    19: "left_index",
    20: "right_index",
    21: "left_thumb",
    22: "right_thumb",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot_index",
    32: "right_foot_index",
}

# Key bones for javelin throwing biomechanics
BONE_PAIRS = {
    # Upper body
    "left_upper_arm": (11, 13),   # left_shoulder -> left_elbow
    "right_upper_arm": (12, 14),  # right_shoulder -> right_elbow
    "left_forearm": (13, 15),     # left_elbow -> left_wrist
    "right_forearm": (14, 16),    # right_elbow -> right_wrist
    "shoulder_width": (11, 12),   # left_shoulder -> right_shoulder
    # Lower body
    "left_thigh": (23, 25),       # left_hip -> left_knee
    "right_thigh": (24, 26),      # right_hip -> right_knee
    "left_shin": (25, 27),        # left_knee -> left_ankle
    "right_shin": (26, 28),       # right_knee -> right_ankle
    "hip_width": (23, 24),        # left_hip -> right_hip
    # Torso
    "left_torso": (11, 23),       # left_shoulder -> left_hip
    "right_torso": (12, 24),      # right_shoulder -> right_hip
}

# Key angles for javelin throwing (vertex_idx, point1_idx, point2_idx)
KEY_ANGLES = {
    "left_elbow": (13, 11, 15),   # elbow angle: shoulder-elbow-wrist
    "right_elbow": (14, 12, 16),
    "left_shoulder": (11, 23, 13),  # shoulder angle: hip-shoulder-elbow
    "right_shoulder": (12, 24, 14),
    "left_knee": (25, 23, 27),    # knee angle: hip-knee-ankle
    "right_knee": (26, 24, 28),
    "left_hip": (23, 11, 25),     # hip angle: shoulder-hip-knee
    "right_hip": (24, 12, 26),
}


@dataclass
class BoneStats:
    """Statistics for a single bone length."""
    mean: float
    std: float
    min: float
    max: float
    samples: int


@dataclass
class AngleStats:
    """Statistics for a joint angle."""
    mean: float
    std: float
    min: float
    max: float
    samples: int


@dataclass
class CalibrationProfile:
    """Calibration profile based on elite throw analysis."""
    bone_lengths: Dict[str, BoneStats] = field(default_factory=dict)
    joint_angles: Dict[str, AngleStats] = field(default_factory=dict)
    visibility_thresholds: Dict[str, float] = field(default_factory=dict)
    movement_velocities: Dict[str, float] = field(default_factory=dict)

    # Constraints derived from analysis
    max_bone_length_change: float = 0.15  # Max 15% change frame-to-frame
    min_visibility_for_tracking: float = 0.3
    max_displacement_per_frame: float = 0.1  # Max 10% of frame per frame

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "bone_lengths": {
                name: {
                    "mean": stats.mean,
                    "std": stats.std,
                    "min": stats.min,
                    "max": stats.max,
                    "samples": stats.samples,
                }
                for name, stats in self.bone_lengths.items()
            },
            "joint_angles": {
                name: {
                    "mean": stats.mean,
                    "std": stats.std,
                    "min": stats.min,
                    "max": stats.max,
                    "samples": stats.samples,
                }
                for name, stats in self.joint_angles.items()
            },
            "visibility_thresholds": self.visibility_thresholds,
            "movement_velocities": self.movement_velocities,
            "constraints": {
                "max_bone_length_change": self.max_bone_length_change,
                "min_visibility_for_tracking": self.min_visibility_for_tracking,
                "max_displacement_per_frame": self.max_displacement_per_frame,
            },
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "CalibrationProfile":
        """Load from dictionary."""
        profile = cls()

        for name, stats in data.get("bone_lengths", {}).items():
            profile.bone_lengths[name] = BoneStats(**stats)

        for name, stats in data.get("joint_angles", {}).items():
            profile.joint_angles[name] = AngleStats(**stats)

        profile.visibility_thresholds = data.get("visibility_thresholds", {})
        profile.movement_velocities = data.get("movement_velocities", {})

        constraints = data.get("constraints", {})
        profile.max_bone_length_change = constraints.get("max_bone_length_change", 0.15)
        profile.min_visibility_for_tracking = constraints.get("min_visibility_for_tracking", 0.3)
        profile.max_displacement_per_frame = constraints.get("max_displacement_per_frame", 0.1)

        return profile


def _distance(p1: Tuple[float, float, float], p2: Tuple[float, float, float]) -> float:
    """Calculate Euclidean distance between two 3D points."""
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 + (p1[2] - p2[2])**2)


def _angle(vertex: Tuple[float, float, float],
           p1: Tuple[float, float, float],
           p2: Tuple[float, float, float]) -> float:
    """Calculate angle at vertex between vectors to p1 and p2 (in degrees)."""
    v1 = np.array([p1[0] - vertex[0], p1[1] - vertex[1], p1[2] - vertex[2]])
    v2 = np.array([p2[0] - vertex[0], p2[1] - vertex[1], p2[2] - vertex[2]])

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    if norm1 < 1e-6 or norm2 < 1e-6:
        return 0.0

    cos_angle = np.dot(v1, v2) / (norm1 * norm2)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    return math.degrees(math.acos(cos_angle))


def analyze_landmarks_file(filepath: Path) -> Dict:
    """Analyze a landmarks JSON file and extract statistics.

    Args:
        filepath: Path to landmarks JSON file

    Returns:
        Dict with bone lengths, angles, and visibility data per frame
    """
    with open(filepath, "r") as f:
        data = json.load(f)

    all_frames = data.get("landmarks", [])

    bone_lengths_per_frame = {name: [] for name in BONE_PAIRS}
    angles_per_frame = {name: [] for name in KEY_ANGLES}
    visibilities = {i: [] for i in range(33)}
    velocities = {i: [] for i in range(33)}

    prev_landmarks = None

    for frame_landmarks in all_frames:
        # Frame landmarks is a list of 33 (x, y, z, visibility) tuples
        if len(frame_landmarks) != 33:
            continue

        # Calculate bone lengths
        for bone_name, (idx1, idx2) in BONE_PAIRS.items():
            lm1 = frame_landmarks[idx1]
            lm2 = frame_landmarks[idx2]

            # Only use if both landmarks are visible enough
            if lm1[3] > 0.3 and lm2[3] > 0.3:
                dist = _distance(lm1[:3], lm2[:3])
                bone_lengths_per_frame[bone_name].append(dist)

        # Calculate angles
        for angle_name, (vertex_idx, p1_idx, p2_idx) in KEY_ANGLES.items():
            vertex = frame_landmarks[vertex_idx]
            p1 = frame_landmarks[p1_idx]
            p2 = frame_landmarks[p2_idx]

            # Only use if all landmarks are visible enough
            if vertex[3] > 0.3 and p1[3] > 0.3 and p2[3] > 0.3:
                angle = _angle(vertex[:3], p1[:3], p2[:3])
                angles_per_frame[angle_name].append(angle)

        # Track visibility
        for i, lm in enumerate(frame_landmarks):
            visibilities[i].append(lm[3])

        # Calculate velocities (displacement between frames)
        if prev_landmarks is not None:
            for i, lm in enumerate(frame_landmarks):
                if lm[3] > 0.3 and prev_landmarks[i][3] > 0.3:
                    vel = _distance(lm[:3], prev_landmarks[i][:3])
                    velocities[i].append(vel)

        prev_landmarks = frame_landmarks

    return {
        "bone_lengths": bone_lengths_per_frame,
        "angles": angles_per_frame,
        "visibilities": visibilities,
        "velocities": velocities,
        "num_frames": len(all_frames),
    }


def create_calibration_profile(poses_dir: Path) -> CalibrationProfile:
    """Create a calibration profile from all elite throw landmark files.

    Args:
        poses_dir: Directory containing landmark JSON files

    Returns:
        CalibrationProfile with aggregated statistics
    """
    profile = CalibrationProfile()

    # Aggregate data from all files
    all_bone_lengths = {name: [] for name in BONE_PAIRS}
    all_angles = {name: [] for name in KEY_ANGLES}
    all_visibilities = {i: [] for i in range(33)}
    all_velocities = {i: [] for i in range(33)}

    json_files = list(poses_dir.glob("*.json"))
    if not json_files:
        logger.warning("No landmark JSON files found in %s", poses_dir)
        return profile

    logger.info("Analyzing %d elite throw files...", len(json_files))

    for filepath in json_files:
        logger.info("  Processing: %s", filepath.name)
        try:
            stats = analyze_landmarks_file(filepath)

            # Aggregate bone lengths
            for name, lengths in stats["bone_lengths"].items():
                all_bone_lengths[name].extend(lengths)

            # Aggregate angles
            for name, angles in stats["angles"].items():
                all_angles[name].extend(angles)

            # Aggregate visibilities
            for i, vis in stats["visibilities"].items():
                all_visibilities[i].extend(vis)

            # Aggregate velocities
            for i, vel in stats["velocities"].items():
                all_velocities[i].extend(vel)

        except Exception as e:
            logger.error("Failed to process %s: %s", filepath.name, e)

    # Calculate statistics for bone lengths
    for name, lengths in all_bone_lengths.items():
        if lengths:
            arr = np.array(lengths)
            profile.bone_lengths[name] = BoneStats(
                mean=float(np.mean(arr)),
                std=float(np.std(arr)),
                min=float(np.min(arr)),
                max=float(np.max(arr)),
                samples=len(arr),
            )

    # Calculate statistics for angles
    for name, angles in all_angles.items():
        if angles:
            arr = np.array(angles)
            profile.joint_angles[name] = AngleStats(
                mean=float(np.mean(arr)),
                std=float(np.std(arr)),
                min=float(np.min(arr)),
                max=float(np.max(arr)),
                samples=len(arr),
            )

    # Calculate visibility thresholds (use 25th percentile as minimum)
    for i, vis in all_visibilities.items():
        if vis:
            arr = np.array(vis)
            profile.visibility_thresholds[LANDMARK_NAMES.get(i, str(i))] = float(np.percentile(arr, 25))

    # Calculate typical movement velocities (95th percentile as max expected)
    for i, vel in all_velocities.items():
        if vel:
            arr = np.array(vel)
            profile.movement_velocities[LANDMARK_NAMES.get(i, str(i))] = float(np.percentile(arr, 95))

    # Derive constraints from data
    if all_bone_lengths:
        # Max bone length change: use 3 sigma of relative changes
        all_changes = []
        for lengths in all_bone_lengths.values():
            if len(lengths) > 1:
                arr = np.array(lengths)
                mean_len = np.mean(arr)
                if mean_len > 0:
                    changes = np.abs(np.diff(arr)) / mean_len
                    all_changes.extend(changes)

        if all_changes:
            profile.max_bone_length_change = float(np.percentile(all_changes, 99))

    # Max displacement per frame: use 99th percentile of velocities
    all_vel = []
    for vel in all_velocities.values():
        all_vel.extend(vel)
    if all_vel:
        profile.max_displacement_per_frame = float(np.percentile(all_vel, 99))

    return profile


def save_calibration_profile(profile: CalibrationProfile, filepath: Path) -> None:
    """Save calibration profile to JSON file."""
    with open(filepath, "w") as f:
        json.dump(profile.to_dict(), f, indent=2)
    logger.info("Saved calibration profile to %s", filepath)


def load_calibration_profile(filepath: Path) -> CalibrationProfile:
    """Load calibration profile from JSON file."""
    with open(filepath, "r") as f:
        data = json.load(f)
    return CalibrationProfile.from_dict(data)


# Singleton for loaded profile
_calibration_profile: Optional[CalibrationProfile] = None


def get_calibration_profile() -> Optional[CalibrationProfile]:
    """Get the loaded calibration profile (singleton)."""
    return _calibration_profile


def set_calibration_profile(profile: CalibrationProfile) -> None:
    """Set the calibration profile (singleton)."""
    global _calibration_profile
    _calibration_profile = profile


def init_calibration(poses_dir: Optional[Path] = None) -> CalibrationProfile:
    """Initialize calibration from elite poses directory.

    Args:
        poses_dir: Directory with elite pose JSON files.
                   If None, uses default location.

    Returns:
        Loaded or created CalibrationProfile
    """
    global _calibration_profile

    if poses_dir is None:
        # Default location
        poses_dir = Path(__file__).parent.parent.parent.parent / "data" / "biomechanics" / "elite_database" / "poses"

    profile_path = poses_dir / "calibration_profile.json"

    # Try to load existing profile
    if profile_path.exists():
        logger.info("Loading existing calibration profile from %s", profile_path)
        _calibration_profile = load_calibration_profile(profile_path)
    else:
        # Create new profile from elite data
        logger.info("Creating new calibration profile from elite poses...")
        _calibration_profile = create_calibration_profile(poses_dir)
        save_calibration_profile(_calibration_profile, profile_path)

    return _calibration_profile


if __name__ == "__main__":
    # CLI for generating calibration profile
    import sys

    logging.basicConfig(level=logging.INFO)

    poses_dir = Path("/Applications/throws_tracker/data/biomechanics/elite_database/poses")

    print(f"Generating calibration profile from: {poses_dir}")
    profile = create_calibration_profile(poses_dir)

    output_path = poses_dir / "calibration_profile.json"
    save_calibration_profile(profile, output_path)

    print(f"\nCalibration profile saved to: {output_path}")
    print(f"\nSummary:")
    print(f"  Bone lengths analyzed: {len(profile.bone_lengths)}")
    print(f"  Joint angles analyzed: {len(profile.joint_angles)}")
    print(f"  Max bone length change: {profile.max_bone_length_change:.3f}")
    print(f"  Max displacement/frame: {profile.max_displacement_per_frame:.3f}")

    print(f"\nBone length statistics:")
    for name, stats in sorted(profile.bone_lengths.items()):
        print(f"  {name}: mean={stats.mean:.4f} std={stats.std:.4f} (n={stats.samples})")

    print(f"\nJoint angle statistics (degrees):")
    for name, stats in sorted(profile.joint_angles.items()):
        print(f"  {name}: mean={stats.mean:.1f}° std={stats.std:.1f}° range=[{stats.min:.1f}°, {stats.max:.1f}°]")
