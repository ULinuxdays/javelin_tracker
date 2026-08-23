"""Deep biomechanical feature extraction from elite javelin throws.

Phase 1 of elite training: Extracts detailed biomechanical features including:
- Throw phase detection (approach, wind-up, release, follow-through)
- Joint velocity and acceleration profiles
- Inter-joint coordination patterns
- Key pose signatures at critical moments
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

logger = logging.getLogger(__name__)

# MediaPipe landmark indices for key joints
LANDMARKS = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}


class ThrowPhase(Enum):
    """Phases of a javelin throw."""
    APPROACH = "approach"        # Running/walking toward throw line
    WIND_UP = "wind_up"          # Arm drawing back, body coiling
    RELEASE = "release"          # Explosive release phase
    FOLLOW_THROUGH = "follow_through"  # Post-release deceleration
    UNKNOWN = "unknown"


@dataclass
class JointTrajectory:
    """Trajectory data for a single joint."""
    name: str
    positions: np.ndarray  # (N, 3) - x, y, z over time
    velocities: np.ndarray  # (N, 3) - velocity vectors
    accelerations: np.ndarray  # (N, 3) - acceleration vectors
    speeds: np.ndarray  # (N,) - scalar speed
    confidences: np.ndarray  # (N,) - confidence values


@dataclass
class ThrowPhaseData:
    """Data for a detected throw phase."""
    phase: ThrowPhase
    start_frame: int
    end_frame: int
    duration_frames: int
    duration_ms: float
    key_features: Dict[str, float] = field(default_factory=dict)


@dataclass
class CoordinationPattern:
    """Inter-joint coordination pattern."""
    joint1: str
    joint2: str
    correlation: float  # Velocity correlation
    phase_lag_frames: float  # Temporal lag between joints
    peak_sync_score: float  # How synchronized at peak velocity


@dataclass
class EliteThrowFeatures:
    """Complete feature set extracted from an elite throw."""
    video_name: str
    fps: float
    total_frames: int

    # Joint trajectories
    trajectories: Dict[str, JointTrajectory] = field(default_factory=dict)

    # Throw phases
    phases: List[ThrowPhaseData] = field(default_factory=list)

    # Coordination patterns
    coordination: List[CoordinationPattern] = field(default_factory=list)

    # Key pose signatures
    key_poses: Dict[str, List[Tuple[float, float, float, float]]] = field(default_factory=dict)

    # Summary statistics
    stats: Dict[str, float] = field(default_factory=dict)


def _compute_velocities(positions: np.ndarray, fps: float) -> np.ndarray:
    """Compute velocities from positions using central differences."""
    if len(positions) < 3:
        return np.zeros_like(positions)

    dt = 1.0 / fps
    velocities = np.zeros_like(positions)

    # Central difference for interior points
    velocities[1:-1] = (positions[2:] - positions[:-2]) / (2 * dt)

    # Forward/backward difference for endpoints
    velocities[0] = (positions[1] - positions[0]) / dt
    velocities[-1] = (positions[-1] - positions[-2]) / dt

    return velocities


def _compute_accelerations(velocities: np.ndarray, fps: float) -> np.ndarray:
    """Compute accelerations from velocities."""
    return _compute_velocities(velocities, fps)


def _smooth_trajectory(data: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Apply Gaussian smoothing to trajectory data."""
    if len(data) < 5:
        return data

    smoothed = np.zeros_like(data)
    for i in range(data.shape[1] if len(data.shape) > 1 else 1):
        if len(data.shape) > 1:
            smoothed[:, i] = gaussian_filter1d(data[:, i], sigma=sigma)
        else:
            smoothed = gaussian_filter1d(data, sigma=sigma)
    return smoothed


def extract_joint_trajectory(
    landmarks_sequence: List[List[Tuple[float, float, float, float]]],
    joint_name: str,
    fps: float,
    smooth: bool = True,
) -> JointTrajectory:
    """Extract trajectory features for a single joint."""
    idx = LANDMARKS.get(joint_name)
    if idx is None:
        raise ValueError(f"Unknown joint: {joint_name}")

    n_frames = len(landmarks_sequence)
    positions = np.zeros((n_frames, 3))
    confidences = np.zeros(n_frames)

    for i, frame_landmarks in enumerate(landmarks_sequence):
        if len(frame_landmarks) > idx:
            x, y, z, c = frame_landmarks[idx]
            positions[i] = [x, y, z]
            confidences[i] = c

    # Smooth positions if requested
    if smooth:
        positions = _smooth_trajectory(positions, sigma=1.5)

    # Compute derivatives
    velocities = _compute_velocities(positions, fps)
    accelerations = _compute_accelerations(velocities, fps)
    speeds = np.linalg.norm(velocities, axis=1)

    return JointTrajectory(
        name=joint_name,
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
        speeds=speeds,
        confidences=confidences,
    )


def detect_throw_phases(
    trajectories: Dict[str, JointTrajectory],
    fps: float,
) -> List[ThrowPhaseData]:
    """Detect throw phases from joint trajectories.

    Uses wrist velocity profile as primary indicator:
    - Low velocity -> APPROACH
    - Velocity decreasing (arm back) -> WIND_UP
    - Peak velocity -> RELEASE
    - Velocity decreasing after peak -> FOLLOW_THROUGH
    """
    phases = []

    # Use throwing arm (typically right) wrist velocity
    wrist_traj = trajectories.get("right_wrist") or trajectories.get("left_wrist")
    if wrist_traj is None:
        logger.warning("No wrist trajectory found for phase detection")
        return phases

    speeds = wrist_traj.speeds
    n_frames = len(speeds)

    if n_frames < 10:
        return phases

    # Smooth speed profile for phase detection
    smooth_speeds = gaussian_filter1d(speeds, sigma=3)

    # Find velocity peaks (potential release points)
    peak_indices, peak_props = signal.find_peaks(
        smooth_speeds,
        height=np.percentile(smooth_speeds, 75),
        distance=int(fps * 0.3),  # At least 0.3s between peaks
        prominence=np.std(smooth_speeds) * 0.5,
    )

    if len(peak_indices) == 0:
        # No clear peaks, treat as single phase
        phases.append(ThrowPhaseData(
            phase=ThrowPhase.UNKNOWN,
            start_frame=0,
            end_frame=n_frames - 1,
            duration_frames=n_frames,
            duration_ms=n_frames * (1000.0 / fps),
        ))
        return phases

    # Use the highest peak as the release point
    main_peak_idx = peak_indices[np.argmax(smooth_speeds[peak_indices])]
    peak_speed = smooth_speeds[main_peak_idx]

    # Define phase boundaries based on velocity thresholds
    threshold_low = peak_speed * 0.2
    threshold_wind = peak_speed * 0.4
    threshold_release = peak_speed * 0.7

    # Find wind-up start (when speed starts increasing toward peak)
    wind_up_start = 0
    for i in range(main_peak_idx - 1, -1, -1):
        if smooth_speeds[i] < threshold_wind:
            wind_up_start = i
            break

    # Find release start (when speed crosses high threshold)
    release_start = wind_up_start
    for i in range(wind_up_start, main_peak_idx):
        if smooth_speeds[i] > threshold_release:
            release_start = i
            break

    # Find follow-through start (after peak)
    follow_start = main_peak_idx

    # Find follow-through end (when speed drops below threshold)
    follow_end = n_frames - 1
    for i in range(main_peak_idx, n_frames):
        if smooth_speeds[i] < threshold_low:
            follow_end = i
            break

    # Create phase records
    if wind_up_start > 5:  # Only add approach if there's enough frames
        phases.append(ThrowPhaseData(
            phase=ThrowPhase.APPROACH,
            start_frame=0,
            end_frame=wind_up_start - 1,
            duration_frames=wind_up_start,
            duration_ms=wind_up_start * (1000.0 / fps),
            key_features={"avg_speed": float(np.mean(smooth_speeds[:wind_up_start]))},
        ))

    if release_start > wind_up_start:
        phases.append(ThrowPhaseData(
            phase=ThrowPhase.WIND_UP,
            start_frame=wind_up_start,
            end_frame=release_start - 1,
            duration_frames=release_start - wind_up_start,
            duration_ms=(release_start - wind_up_start) * (1000.0 / fps),
            key_features={
                "speed_increase": float(smooth_speeds[release_start] - smooth_speeds[wind_up_start]),
                "avg_acceleration": float(np.mean(np.abs(wrist_traj.accelerations[wind_up_start:release_start]))),
            },
        ))

    phases.append(ThrowPhaseData(
        phase=ThrowPhase.RELEASE,
        start_frame=release_start,
        end_frame=follow_start,
        duration_frames=follow_start - release_start + 1,
        duration_ms=(follow_start - release_start + 1) * (1000.0 / fps),
        key_features={
            "peak_speed": float(peak_speed),
            "peak_frame": int(main_peak_idx),
            "peak_acceleration": float(np.max(np.linalg.norm(wrist_traj.accelerations[release_start:follow_start+1], axis=1))),
        },
    ))

    if follow_end > follow_start:
        phases.append(ThrowPhaseData(
            phase=ThrowPhase.FOLLOW_THROUGH,
            start_frame=follow_start + 1,
            end_frame=follow_end,
            duration_frames=follow_end - follow_start,
            duration_ms=(follow_end - follow_start) * (1000.0 / fps),
            key_features={
                "deceleration": float(np.mean(np.linalg.norm(wrist_traj.accelerations[follow_start:follow_end], axis=1))),
            },
        ))

    return phases


def compute_coordination_patterns(
    trajectories: Dict[str, JointTrajectory],
    joint_pairs: List[Tuple[str, str]],
) -> List[CoordinationPattern]:
    """Compute inter-joint coordination patterns."""
    patterns = []

    for joint1, joint2 in joint_pairs:
        traj1 = trajectories.get(joint1)
        traj2 = trajectories.get(joint2)

        if traj1 is None or traj2 is None:
            continue

        # Velocity correlation
        speeds1 = traj1.speeds
        speeds2 = traj2.speeds

        if len(speeds1) != len(speeds2) or len(speeds1) < 10:
            continue

        # Normalize and compute correlation
        s1_norm = (speeds1 - np.mean(speeds1)) / (np.std(speeds1) + 1e-8)
        s2_norm = (speeds2 - np.mean(speeds2)) / (np.std(speeds2) + 1e-8)

        correlation = float(np.corrcoef(s1_norm, s2_norm)[0, 1])

        # Cross-correlation for phase lag
        cross_corr = np.correlate(s1_norm, s2_norm, mode='full')
        lag_idx = np.argmax(cross_corr) - len(s1_norm) + 1

        # Sync score at peak (how close are peaks?)
        peak1 = np.argmax(speeds1)
        peak2 = np.argmax(speeds2)
        peak_diff = abs(peak1 - peak2)
        sync_score = 1.0 / (1.0 + peak_diff / 10.0)  # Normalize to 0-1

        patterns.append(CoordinationPattern(
            joint1=joint1,
            joint2=joint2,
            correlation=correlation if np.isfinite(correlation) else 0.0,
            phase_lag_frames=float(lag_idx),
            peak_sync_score=float(sync_score),
        ))

    return patterns


def extract_key_poses(
    landmarks_sequence: List[List[Tuple[float, float, float, float]]],
    phases: List[ThrowPhaseData],
    trajectories: Dict[str, JointTrajectory],
) -> Dict[str, List[Tuple[float, float, float, float]]]:
    """Extract key pose signatures at critical moments."""
    key_poses = {}

    for phase_data in phases:
        phase_name = phase_data.phase.value

        # Get pose at phase midpoint
        mid_frame = (phase_data.start_frame + phase_data.end_frame) // 2
        if mid_frame < len(landmarks_sequence):
            key_poses[f"{phase_name}_mid"] = landmarks_sequence[mid_frame]

        # For release phase, get pose at peak velocity
        if phase_data.phase == ThrowPhase.RELEASE:
            peak_frame = phase_data.key_features.get("peak_frame")
            if peak_frame and int(peak_frame) < len(landmarks_sequence):
                key_poses["release_peak"] = landmarks_sequence[int(peak_frame)]

    return key_poses


def compute_summary_stats(
    trajectories: Dict[str, JointTrajectory],
    phases: List[ThrowPhaseData],
    fps: float,
) -> Dict[str, float]:
    """Compute summary statistics for the throw."""
    stats = {}

    # Wrist peak speed
    wrist = trajectories.get("right_wrist") or trajectories.get("left_wrist")
    if wrist:
        stats["wrist_peak_speed"] = float(np.max(wrist.speeds))
        stats["wrist_avg_speed"] = float(np.mean(wrist.speeds))
        stats["wrist_peak_acceleration"] = float(np.max(np.linalg.norm(wrist.accelerations, axis=1)))

    # Elbow metrics
    elbow = trajectories.get("right_elbow") or trajectories.get("left_elbow")
    if elbow:
        stats["elbow_peak_speed"] = float(np.max(elbow.speeds))
        stats["elbow_range_of_motion"] = float(np.max(elbow.positions[:, 0]) - np.min(elbow.positions[:, 0]))

    # Shoulder metrics
    shoulder = trajectories.get("right_shoulder") or trajectories.get("left_shoulder")
    if shoulder:
        stats["shoulder_peak_speed"] = float(np.max(shoulder.speeds))

    # Hip metrics (stability indicator)
    hip = trajectories.get("right_hip") or trajectories.get("left_hip")
    if hip:
        stats["hip_stability"] = float(1.0 / (np.std(hip.positions[:, 1]) + 0.01))  # Lower y-variance = more stable

    # Phase durations
    for phase_data in phases:
        stats[f"{phase_data.phase.value}_duration_ms"] = phase_data.duration_ms

    # Release phase specific
    release_phases = [p for p in phases if p.phase == ThrowPhase.RELEASE]
    if release_phases:
        release = release_phases[0]
        stats["release_peak_speed"] = release.key_features.get("peak_speed", 0.0)

    return stats


def extract_features_from_landmarks(
    landmarks_sequence: List[List[Tuple[float, float, float, float]]],
    video_name: str,
    fps: float,
) -> EliteThrowFeatures:
    """Extract all features from a landmark sequence.

    Args:
        landmarks_sequence: List of frames, each containing 33 landmarks
        video_name: Name of the source video
        fps: Video frame rate

    Returns:
        EliteThrowFeatures with all extracted features
    """
    features = EliteThrowFeatures(
        video_name=video_name,
        fps=fps,
        total_frames=len(landmarks_sequence),
    )

    # Extract trajectories for key joints
    key_joints = [
        "right_wrist", "left_wrist",
        "right_elbow", "left_elbow",
        "right_shoulder", "left_shoulder",
        "right_hip", "left_hip",
        "right_knee", "left_knee",
        "right_ankle", "left_ankle",
    ]

    for joint in key_joints:
        try:
            features.trajectories[joint] = extract_joint_trajectory(
                landmarks_sequence, joint, fps
            )
        except Exception as e:
            logger.warning("Failed to extract trajectory for %s: %s", joint, e)

    # Detect throw phases
    features.phases = detect_throw_phases(features.trajectories, fps)

    # Compute coordination patterns
    coordination_pairs = [
        ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist"),
        ("right_shoulder", "right_wrist"),
        ("right_hip", "right_shoulder"),
        ("left_hip", "right_hip"),
        ("right_knee", "right_ankle"),
    ]
    features.coordination = compute_coordination_patterns(features.trajectories, coordination_pairs)

    # Extract key poses
    features.key_poses = extract_key_poses(landmarks_sequence, features.phases, features.trajectories)

    # Compute summary stats
    features.stats = compute_summary_stats(features.trajectories, features.phases, fps)

    return features


def load_landmarks_from_json(filepath: Path) -> Tuple[List[List[Tuple[float, float, float, float]]], float]:
    """Load landmarks sequence from JSON file."""
    with open(filepath, "r") as f:
        data = json.load(f)

    landmarks = data.get("landmarks", [])
    fps = data.get("fps", 30.0)

    return landmarks, fps


def extract_features_from_file(filepath: Path) -> EliteThrowFeatures:
    """Extract features from a landmarks JSON file."""
    landmarks, fps = load_landmarks_from_json(filepath)
    video_name = filepath.stem
    return extract_features_from_landmarks(landmarks, video_name, fps)


def _to_python_type(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: _to_python_type(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_to_python_type(v) for v in obj]
    return obj


def features_to_dict(features: EliteThrowFeatures) -> Dict:
    """Convert features to JSON-serializable dict."""
    result = {
        "video_name": features.video_name,
        "fps": float(features.fps),
        "total_frames": int(features.total_frames),
        "phases": [
            {
                "phase": p.phase.value,
                "start_frame": int(p.start_frame),
                "end_frame": int(p.end_frame),
                "duration_frames": int(p.duration_frames),
                "duration_ms": float(p.duration_ms),
                "key_features": _to_python_type(p.key_features),
            }
            for p in features.phases
        ],
        "coordination": [
            {
                "joint1": c.joint1,
                "joint2": c.joint2,
                "correlation": float(c.correlation),
                "phase_lag_frames": float(c.phase_lag_frames),
                "peak_sync_score": float(c.peak_sync_score),
            }
            for c in features.coordination
        ],
        "stats": _to_python_type(features.stats),
        "trajectory_summary": {
            name: {
                "peak_speed": float(np.max(traj.speeds)),
                "avg_speed": float(np.mean(traj.speeds)),
                "peak_acceleration": float(np.max(np.linalg.norm(traj.accelerations, axis=1))),
                "range_x": float(np.max(traj.positions[:, 0]) - np.min(traj.positions[:, 0])),
                "range_y": float(np.max(traj.positions[:, 1]) - np.min(traj.positions[:, 1])),
            }
            for name, traj in features.trajectories.items()
        },
    }
    return result


def process_all_elite_videos(poses_dir: Path) -> Dict[str, EliteThrowFeatures]:
    """Process all elite landmark files and extract features."""
    results = {}

    json_files = list(poses_dir.glob("*.json"))
    # Skip the calibration and feature output files
    skip_names = ["calibration", "elite_features", "elite_aggregate"]
    json_files = [f for f in json_files if not any(s in f.name.lower() for s in skip_names)]

    logger.info("Processing %d elite throw files for feature extraction...", len(json_files))

    for filepath in json_files:
        logger.info("  Extracting features from: %s", filepath.name)
        try:
            features = extract_features_from_file(filepath)
            results[filepath.stem] = features

            # Log summary
            logger.info("    Frames: %d, Phases: %d, Peak wrist speed: %.4f",
                       features.total_frames,
                       len(features.phases),
                       features.stats.get("wrist_peak_speed", 0))
        except Exception as e:
            logger.error("    Failed to extract features: %s", e)

    return results


def save_extracted_features(features_dict: Dict[str, EliteThrowFeatures], output_path: Path) -> None:
    """Save extracted features to JSON."""
    output = {
        name: features_to_dict(features)
        for name, features in features_dict.items()
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info("Saved extracted features to %s", output_path)


def compute_aggregate_elite_profile(features_dict: Dict[str, EliteThrowFeatures]) -> Dict:
    """Compute aggregate statistics across all elite throws."""
    if not features_dict:
        return {}

    # Collect stats across all throws
    all_stats = [f.stats for f in features_dict.values()]

    # Aggregate numeric stats
    aggregate = {}
    stat_keys = set()
    for s in all_stats:
        stat_keys.update(s.keys())

    for key in stat_keys:
        values = [s.get(key) for s in all_stats if s.get(key) is not None]
        if values:
            aggregate[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "n_samples": len(values),
            }

    # Aggregate coordination patterns
    all_coordination = []
    for f in features_dict.values():
        all_coordination.extend(f.coordination)

    coord_by_pair = {}
    for c in all_coordination:
        pair_key = f"{c.joint1}-{c.joint2}"
        if pair_key not in coord_by_pair:
            coord_by_pair[pair_key] = []
        coord_by_pair[pair_key].append(c)

    coordination_summary = {}
    for pair_key, patterns in coord_by_pair.items():
        correlations = [p.correlation for p in patterns]
        lags = [p.phase_lag_frames for p in patterns]
        syncs = [p.peak_sync_score for p in patterns]

        coordination_summary[pair_key] = {
            "avg_correlation": float(np.mean(correlations)),
            "std_correlation": float(np.std(correlations)),
            "avg_phase_lag": float(np.mean(lags)),
            "avg_sync_score": float(np.mean(syncs)),
            "n_samples": len(patterns),
        }

    # Phase timing statistics
    phase_stats = {}
    for phase in ThrowPhase:
        if phase == ThrowPhase.UNKNOWN:
            continue

        durations = []
        for f in features_dict.values():
            for p in f.phases:
                if p.phase == phase:
                    durations.append(p.duration_ms)

        if durations:
            phase_stats[phase.value] = {
                "avg_duration_ms": float(np.mean(durations)),
                "std_duration_ms": float(np.std(durations)),
                "min_duration_ms": float(np.min(durations)),
                "max_duration_ms": float(np.max(durations)),
                "n_samples": len(durations),
            }

    return {
        "n_throws": len(features_dict),
        "stats": aggregate,
        "coordination": coordination_summary,
        "phase_timing": phase_stats,
    }


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)

    poses_dir = Path("/Applications/throws_tracker/data/biomechanics/elite_database/poses")

    print(f"Extracting features from elite throws in: {poses_dir}")

    # Process all elite videos
    features = process_all_elite_videos(poses_dir)

    # Save individual features
    features_path = poses_dir / "elite_features.json"
    save_extracted_features(features, features_path)

    # Compute and save aggregate profile
    aggregate = compute_aggregate_elite_profile(features)
    aggregate_path = poses_dir / "elite_aggregate_profile.json"
    with open(aggregate_path, "w") as f:
        json.dump(aggregate, f, indent=2)

    print(f"\nExtraction complete!")
    print(f"  Individual features: {features_path}")
    print(f"  Aggregate profile: {aggregate_path}")

    print(f"\nAggregate Summary:")
    print(f"  Total throws analyzed: {aggregate.get('n_throws', 0)}")

    if "stats" in aggregate:
        print(f"\n  Key Statistics:")
        for key in ["wrist_peak_speed", "elbow_peak_speed", "release_peak_speed"]:
            if key in aggregate["stats"]:
                s = aggregate["stats"][key]
                print(f"    {key}: {s['mean']:.4f} ± {s['std']:.4f}")

    if "phase_timing" in aggregate:
        print(f"\n  Phase Timing:")
        for phase, timing in aggregate["phase_timing"].items():
            print(f"    {phase}: {timing['avg_duration_ms']:.1f}ms ± {timing['std_duration_ms']:.1f}ms")
