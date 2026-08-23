"""Phase-specific biomechanical models for javelin throws.

Phase 2: Creates detailed models for each throw phase with:
- Phase-specific velocity profiles
- Joint position expectations
- Transition pattern learning
- Phase-aware constraint enforcement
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
from scipy.ndimage import gaussian_filter1d

logger = logging.getLogger(__name__)

# MediaPipe landmark indices
LANDMARKS = {
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
}

# Throwing arm joints (typically right for right-handed throwers)
THROWING_ARM = ["right_shoulder", "right_elbow", "right_wrist"]
SUPPORT_ARM = ["left_shoulder", "left_elbow", "left_wrist"]
LOWER_BODY = ["left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]


class ThrowPhase(Enum):
    APPROACH = "approach"
    WIND_UP = "wind_up"
    RELEASE = "release"
    FOLLOW_THROUGH = "follow_through"


@dataclass
class JointPhaseProfile:
    """Profile for a joint during a specific phase."""
    joint_name: str
    phase: ThrowPhase

    # Position expectations (normalized coordinates)
    position_mean: np.ndarray = field(default_factory=lambda: np.zeros(3))
    position_std: np.ndarray = field(default_factory=lambda: np.ones(3))
    position_min: np.ndarray = field(default_factory=lambda: np.zeros(3))
    position_max: np.ndarray = field(default_factory=lambda: np.ones(3))

    # Velocity expectations
    velocity_mean: float = 0.0
    velocity_std: float = 1.0
    velocity_min: float = 0.0
    velocity_max: float = 10.0

    # Acceleration expectations
    accel_mean: float = 0.0
    accel_std: float = 1.0

    # Sample count
    n_samples: int = 0


@dataclass
class PhaseTransitionProfile:
    """Profile for transitions between phases."""
    from_phase: ThrowPhase
    to_phase: ThrowPhase

    # Velocity trigger thresholds
    velocity_threshold: float = 0.0
    velocity_direction: str = "increasing"  # or "decreasing"

    # Duration expectations
    typical_duration_frames: int = 3
    min_duration_frames: int = 1
    max_duration_frames: int = 10

    # Joint signatures at transition
    joint_velocities: Dict[str, float] = field(default_factory=dict)

    n_samples: int = 0


@dataclass
class PhaseConstraints:
    """Constraints to enforce during a specific phase."""
    phase: ThrowPhase

    # Velocity constraints
    max_joint_velocity: Dict[str, float] = field(default_factory=dict)
    min_joint_velocity: Dict[str, float] = field(default_factory=dict)

    # Position constraints (relative to body)
    wrist_above_shoulder: bool = False  # During wind-up
    elbow_bent_min: float = 0.0  # Minimum elbow angle
    elbow_bent_max: float = 180.0  # Maximum elbow angle

    # Coordination constraints
    arm_hip_sync_required: bool = False
    min_coordination_score: float = 0.0


@dataclass
class PhaseSpecificModel:
    """Complete phase-specific model for javelin throws."""

    # Per-phase joint profiles
    joint_profiles: Dict[str, Dict[str, JointPhaseProfile]] = field(default_factory=dict)

    # Transition profiles
    transitions: List[PhaseTransitionProfile] = field(default_factory=list)

    # Phase constraints
    constraints: Dict[str, PhaseConstraints] = field(default_factory=dict)

    # Phase sequence patterns observed
    valid_sequences: List[List[str]] = field(default_factory=list)

    # Timing statistics
    phase_durations: Dict[str, Dict[str, float]] = field(default_factory=dict)


def extract_phase_segments(
    landmarks_sequence: List[List[Tuple[float, float, float, float]]],
    phases: List[Dict],
    fps: float,
) -> Dict[str, List[Dict]]:
    """Extract landmark segments for each phase.

    Args:
        landmarks_sequence: Full sequence of landmarks
        phases: Phase detection results with start/end frames
        fps: Video frame rate

    Returns:
        Dict mapping phase names to list of segment data
    """
    segments = {phase.value: [] for phase in ThrowPhase}

    for phase_data in phases:
        phase_name = phase_data.get("phase", "unknown")
        if phase_name == "unknown":
            continue

        start = phase_data.get("start_frame", 0)
        end = phase_data.get("end_frame", start)

        if end >= len(landmarks_sequence):
            end = len(landmarks_sequence) - 1

        segment_landmarks = landmarks_sequence[start:end + 1]

        if segment_landmarks:
            segments[phase_name].append({
                "start_frame": start,
                "end_frame": end,
                "landmarks": segment_landmarks,
                "duration_frames": end - start + 1,
                "duration_ms": (end - start + 1) * (1000.0 / fps),
            })

    return segments


def compute_joint_phase_profile(
    segments: List[Dict],
    joint_name: str,
    phase: ThrowPhase,
    fps: float,
) -> JointPhaseProfile:
    """Compute profile for a joint during a specific phase."""
    profile = JointPhaseProfile(joint_name=joint_name, phase=phase)

    joint_idx = LANDMARKS.get(joint_name)
    if joint_idx is None:
        return profile

    all_positions = []
    all_velocities = []
    all_accels = []

    for segment in segments:
        landmarks = segment.get("landmarks", [])
        if len(landmarks) < 3:
            continue

        # Extract positions for this joint
        positions = []
        for frame_lms in landmarks:
            if joint_idx < len(frame_lms):
                lm = frame_lms[joint_idx]
                if lm[3] > 0.3:  # Confidence threshold
                    positions.append([lm[0], lm[1], lm[2]])

        if len(positions) < 3:
            continue

        positions = np.array(positions)
        all_positions.extend(positions.tolist())

        # Compute velocities
        dt = 1.0 / fps
        velocities = np.zeros(len(positions))
        for i in range(1, len(positions)):
            diff = positions[i] - positions[i - 1]
            velocities[i] = np.linalg.norm(diff) / dt

        all_velocities.extend(velocities[1:].tolist())

        # Compute accelerations
        if len(velocities) > 2:
            accels = np.diff(velocities) / dt
            all_accels.extend(accels.tolist())

    if all_positions:
        positions_arr = np.array(all_positions)
        profile.position_mean = np.mean(positions_arr, axis=0)
        profile.position_std = np.std(positions_arr, axis=0)
        profile.position_min = np.min(positions_arr, axis=0)
        profile.position_max = np.max(positions_arr, axis=0)
        profile.n_samples = len(all_positions)

    if all_velocities:
        profile.velocity_mean = float(np.mean(all_velocities))
        profile.velocity_std = float(np.std(all_velocities))
        profile.velocity_min = float(np.min(all_velocities))
        profile.velocity_max = float(np.max(all_velocities))

    if all_accels:
        profile.accel_mean = float(np.mean(all_accels))
        profile.accel_std = float(np.std(all_accels))

    return profile


def learn_transition_patterns(
    all_phases: List[List[Dict]],
    all_landmarks: List[List[List[Tuple[float, float, float, float]]]],
    fps: float,
) -> List[PhaseTransitionProfile]:
    """Learn transition patterns from multiple throws."""
    transitions = []

    # Define expected transitions
    transition_pairs = [
        (ThrowPhase.APPROACH, ThrowPhase.WIND_UP),
        (ThrowPhase.WIND_UP, ThrowPhase.RELEASE),
        (ThrowPhase.RELEASE, ThrowPhase.FOLLOW_THROUGH),
    ]

    for from_phase, to_phase in transition_pairs:
        trans = PhaseTransitionProfile(from_phase=from_phase, to_phase=to_phase)

        durations = []
        velocities_at_transition = {joint: [] for joint in LANDMARKS.keys()}

        for phases, landmarks in zip(all_phases, all_landmarks):
            # Find transitions in this throw
            for i in range(len(phases) - 1):
                if phases[i].get("phase") == from_phase.value and \
                   phases[i + 1].get("phase") == to_phase.value:

                    # Get transition frame
                    trans_frame = phases[i + 1].get("start_frame", 0)

                    # Duration of from_phase
                    from_start = phases[i].get("start_frame", 0)
                    from_end = phases[i].get("end_frame", from_start)
                    durations.append(from_end - from_start + 1)

                    # Velocities at transition
                    if trans_frame > 0 and trans_frame < len(landmarks):
                        prev_lms = landmarks[trans_frame - 1]
                        curr_lms = landmarks[trans_frame]
                        dt = 1.0 / fps

                        for joint_name, idx in LANDMARKS.items():
                            if idx < len(prev_lms) and idx < len(curr_lms):
                                prev = prev_lms[idx]
                                curr = curr_lms[idx]
                                if prev[3] > 0.3 and curr[3] > 0.3:
                                    diff = np.array([curr[0] - prev[0],
                                                   curr[1] - prev[1],
                                                   curr[2] - prev[2]])
                                    vel = np.linalg.norm(diff) / dt
                                    velocities_at_transition[joint_name].append(vel)

                    trans.n_samples += 1

        if durations:
            trans.typical_duration_frames = int(np.median(durations))
            trans.min_duration_frames = int(np.min(durations))
            trans.max_duration_frames = int(np.max(durations))

        for joint_name, vels in velocities_at_transition.items():
            if vels:
                trans.joint_velocities[joint_name] = float(np.mean(vels))

        # Set velocity threshold based on wrist velocity
        if "right_wrist" in trans.joint_velocities:
            if to_phase == ThrowPhase.RELEASE:
                trans.velocity_threshold = trans.joint_velocities["right_wrist"] * 0.8
                trans.velocity_direction = "increasing"
            elif to_phase == ThrowPhase.FOLLOW_THROUGH:
                trans.velocity_threshold = trans.joint_velocities["right_wrist"] * 0.5
                trans.velocity_direction = "decreasing"

        transitions.append(trans)

    return transitions


def build_phase_constraints(joint_profiles: Dict[str, Dict[str, JointPhaseProfile]]) -> Dict[str, PhaseConstraints]:
    """Build constraints for each phase based on learned profiles."""
    constraints = {}

    for phase in ThrowPhase:
        phase_name = phase.value
        pc = PhaseConstraints(phase=phase)

        # Get profiles for this phase
        profiles = {
            joint: joint_profiles.get(joint, {}).get(phase_name)
            for joint in LANDMARKS.keys()
        }

        # Set velocity constraints (mean + 3*std as max)
        for joint_name, profile in profiles.items():
            if profile and profile.n_samples > 0:
                pc.max_joint_velocity[joint_name] = profile.velocity_mean + 3 * profile.velocity_std
                pc.min_joint_velocity[joint_name] = max(0, profile.velocity_mean - 2 * profile.velocity_std)

        # Phase-specific constraints
        if phase == ThrowPhase.WIND_UP:
            pc.wrist_above_shoulder = False  # Arm typically drawing back
            pc.arm_hip_sync_required = True
            pc.min_coordination_score = 0.6

        elif phase == ThrowPhase.RELEASE:
            pc.wrist_above_shoulder = True  # Arm coming forward/up
            pc.arm_hip_sync_required = True
            pc.min_coordination_score = 0.7

        elif phase == ThrowPhase.FOLLOW_THROUGH:
            pc.arm_hip_sync_required = False
            pc.min_coordination_score = 0.3

        constraints[phase_name] = pc

    return constraints


def build_phase_specific_model(
    elite_features_path: Path,
    elite_poses_dir: Path,
) -> PhaseSpecificModel:
    """Build complete phase-specific model from elite data.

    Args:
        elite_features_path: Path to elite_features.json
        elite_poses_dir: Directory with landmark JSON files

    Returns:
        PhaseSpecificModel with learned profiles
    """
    model = PhaseSpecificModel()

    # Load elite features
    with open(elite_features_path, "r") as f:
        elite_features = json.load(f)

    # Collect all phases and landmarks
    all_phases = []
    all_landmarks = []

    for video_name, features in elite_features.items():
        phases = features.get("phases", [])
        if not phases:
            continue

        # Load corresponding landmarks
        landmarks_file = elite_poses_dir / f"{video_name}.json"
        if not landmarks_file.exists():
            continue

        with open(landmarks_file, "r") as f:
            pose_data = json.load(f)

        landmarks = pose_data.get("landmarks", [])
        fps = pose_data.get("fps", 30.0)

        if not landmarks:
            continue

        all_phases.append(phases)
        all_landmarks.append(landmarks)

        # Extract segments for each phase
        segments = extract_phase_segments(landmarks, phases, fps)

        # Build joint profiles for each phase
        for phase in ThrowPhase:
            phase_name = phase.value
            phase_segments = segments.get(phase_name, [])

            if not phase_segments:
                continue

            for joint_name in LANDMARKS.keys():
                profile = compute_joint_phase_profile(
                    phase_segments, joint_name, phase, fps
                )

                if joint_name not in model.joint_profiles:
                    model.joint_profiles[joint_name] = {}

                # Merge with existing profile
                existing = model.joint_profiles[joint_name].get(phase_name)
                if existing and existing.n_samples > 0:
                    # Weighted average
                    total = existing.n_samples + profile.n_samples
                    w1 = existing.n_samples / total
                    w2 = profile.n_samples / total

                    profile.position_mean = w1 * existing.position_mean + w2 * profile.position_mean
                    profile.velocity_mean = w1 * existing.velocity_mean + w2 * profile.velocity_mean
                    profile.n_samples = total

                model.joint_profiles[joint_name][phase_name] = profile

        # Store phase durations
        for phase_data in phases:
            phase_name = phase_data.get("phase")
            if phase_name and phase_name != "unknown":
                if phase_name not in model.phase_durations:
                    model.phase_durations[phase_name] = {"durations": []}
                model.phase_durations[phase_name]["durations"].append(
                    phase_data.get("duration_ms", 0)
                )

    # Learn transition patterns
    model.transitions = learn_transition_patterns(all_phases, all_landmarks, fps)

    # Build phase constraints
    model.constraints = build_phase_constraints(model.joint_profiles)

    # Define valid phase sequences
    model.valid_sequences = [
        ["approach", "wind_up", "release", "follow_through"],
        ["wind_up", "release", "follow_through"],
        ["release", "follow_through"],
    ]

    # Compute duration statistics
    for phase_name, dur_data in model.phase_durations.items():
        durations = dur_data.get("durations", [])
        if durations:
            model.phase_durations[phase_name] = {
                "mean_ms": float(np.mean(durations)),
                "std_ms": float(np.std(durations)),
                "min_ms": float(np.min(durations)),
                "max_ms": float(np.max(durations)),
                "n_samples": len(durations),
            }

    return model


def save_phase_model(model: PhaseSpecificModel, filepath: Path) -> None:
    """Save phase-specific model to JSON."""
    output = {
        "joint_profiles": {},
        "transitions": [],
        "constraints": {},
        "valid_sequences": model.valid_sequences,
        "phase_durations": model.phase_durations,
    }

    # Serialize joint profiles
    for joint_name, phase_profiles in model.joint_profiles.items():
        output["joint_profiles"][joint_name] = {}
        for phase_name, profile in phase_profiles.items():
            output["joint_profiles"][joint_name][phase_name] = {
                "position_mean": profile.position_mean.tolist(),
                "position_std": profile.position_std.tolist(),
                "position_min": profile.position_min.tolist(),
                "position_max": profile.position_max.tolist(),
                "velocity_mean": profile.velocity_mean,
                "velocity_std": profile.velocity_std,
                "velocity_min": profile.velocity_min,
                "velocity_max": profile.velocity_max,
                "accel_mean": profile.accel_mean,
                "accel_std": profile.accel_std,
                "n_samples": profile.n_samples,
            }

    # Serialize transitions
    for trans in model.transitions:
        output["transitions"].append({
            "from_phase": trans.from_phase.value,
            "to_phase": trans.to_phase.value,
            "velocity_threshold": trans.velocity_threshold,
            "velocity_direction": trans.velocity_direction,
            "typical_duration_frames": trans.typical_duration_frames,
            "min_duration_frames": trans.min_duration_frames,
            "max_duration_frames": trans.max_duration_frames,
            "joint_velocities": trans.joint_velocities,
            "n_samples": trans.n_samples,
        })

    # Serialize constraints
    for phase_name, constraints in model.constraints.items():
        output["constraints"][phase_name] = {
            "max_joint_velocity": constraints.max_joint_velocity,
            "min_joint_velocity": constraints.min_joint_velocity,
            "wrist_above_shoulder": constraints.wrist_above_shoulder,
            "elbow_bent_min": constraints.elbow_bent_min,
            "elbow_bent_max": constraints.elbow_bent_max,
            "arm_hip_sync_required": constraints.arm_hip_sync_required,
            "min_coordination_score": constraints.min_coordination_score,
        }

    with open(filepath, "w") as f:
        json.dump(output, f, indent=2)

    logger.info("Saved phase-specific model to %s", filepath)


def load_phase_model(filepath: Path) -> PhaseSpecificModel:
    """Load phase-specific model from JSON."""
    with open(filepath, "r") as f:
        data = json.load(f)

    model = PhaseSpecificModel()

    # Load joint profiles
    for joint_name, phase_profiles in data.get("joint_profiles", {}).items():
        model.joint_profiles[joint_name] = {}
        for phase_name, profile_data in phase_profiles.items():
            profile = JointPhaseProfile(
                joint_name=joint_name,
                phase=ThrowPhase(phase_name),
            )
            profile.position_mean = np.array(profile_data["position_mean"])
            profile.position_std = np.array(profile_data["position_std"])
            profile.position_min = np.array(profile_data["position_min"])
            profile.position_max = np.array(profile_data["position_max"])
            profile.velocity_mean = profile_data["velocity_mean"]
            profile.velocity_std = profile_data["velocity_std"]
            profile.velocity_min = profile_data["velocity_min"]
            profile.velocity_max = profile_data["velocity_max"]
            profile.accel_mean = profile_data["accel_mean"]
            profile.accel_std = profile_data["accel_std"]
            profile.n_samples = profile_data["n_samples"]
            model.joint_profiles[joint_name][phase_name] = profile

    # Load transitions
    for trans_data in data.get("transitions", []):
        trans = PhaseTransitionProfile(
            from_phase=ThrowPhase(trans_data["from_phase"]),
            to_phase=ThrowPhase(trans_data["to_phase"]),
        )
        trans.velocity_threshold = trans_data["velocity_threshold"]
        trans.velocity_direction = trans_data["velocity_direction"]
        trans.typical_duration_frames = trans_data["typical_duration_frames"]
        trans.min_duration_frames = trans_data["min_duration_frames"]
        trans.max_duration_frames = trans_data["max_duration_frames"]
        trans.joint_velocities = trans_data["joint_velocities"]
        trans.n_samples = trans_data["n_samples"]
        model.transitions.append(trans)

    # Load constraints
    for phase_name, constraints_data in data.get("constraints", {}).items():
        pc = PhaseConstraints(phase=ThrowPhase(phase_name))
        pc.max_joint_velocity = constraints_data["max_joint_velocity"]
        pc.min_joint_velocity = constraints_data["min_joint_velocity"]
        pc.wrist_above_shoulder = constraints_data["wrist_above_shoulder"]
        pc.elbow_bent_min = constraints_data["elbow_bent_min"]
        pc.elbow_bent_max = constraints_data["elbow_bent_max"]
        pc.arm_hip_sync_required = constraints_data["arm_hip_sync_required"]
        pc.min_coordination_score = constraints_data["min_coordination_score"]
        model.constraints[phase_name] = pc

    model.valid_sequences = data.get("valid_sequences", [])
    model.phase_durations = data.get("phase_durations", {})

    return model


# Singleton
_phase_model: Optional[PhaseSpecificModel] = None


def get_phase_model() -> Optional[PhaseSpecificModel]:
    """Get loaded phase model."""
    return _phase_model


def init_phase_model(poses_dir: Optional[Path] = None) -> PhaseSpecificModel:
    """Initialize phase-specific model."""
    global _phase_model

    if poses_dir is None:
        poses_dir = Path(__file__).parent.parent.parent.parent / "data" / "biomechanics" / "elite_database" / "poses"

    model_path = poses_dir / "phase_specific_model.json"
    features_path = poses_dir / "elite_features.json"

    if model_path.exists():
        logger.info("Loading existing phase-specific model...")
        _phase_model = load_phase_model(model_path)
    elif features_path.exists():
        logger.info("Building phase-specific model from elite features...")
        _phase_model = build_phase_specific_model(features_path, poses_dir)
        save_phase_model(_phase_model, model_path)
    else:
        logger.warning("No elite data found; using default phase model")
        _phase_model = PhaseSpecificModel()

    return _phase_model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    poses_dir = Path("/Applications/throws_tracker/data/biomechanics/elite_database/poses")

    print("Building phase-specific model from elite data...")
    model = init_phase_model(poses_dir)

    print(f"\nPhase-Specific Model Summary:")
    print(f"  Joints with profiles: {len(model.joint_profiles)}")
    print(f"  Transition patterns: {len(model.transitions)}")
    print(f"  Phase constraints: {len(model.constraints)}")

    print(f"\nPhase Durations (from elite throws):")
    for phase_name, stats in model.phase_durations.items():
        if isinstance(stats, dict) and "mean_ms" in stats:
            print(f"  {phase_name}: {stats['mean_ms']:.1f}ms ± {stats['std_ms']:.1f}ms (n={stats['n_samples']})")

    print(f"\nTransition Patterns:")
    for trans in model.transitions:
        print(f"  {trans.from_phase.value} -> {trans.to_phase.value}:")
        print(f"    Velocity threshold: {trans.velocity_threshold:.3f}")
        print(f"    Typical duration: {trans.typical_duration_frames} frames")
        if trans.joint_velocities.get("right_wrist"):
            print(f"    Wrist velocity at transition: {trans.joint_velocities['right_wrist']:.3f}")

    print(f"\nVelocity Profiles by Phase (right_wrist):")
    wrist_profiles = model.joint_profiles.get("right_wrist", {})
    for phase_name, profile in wrist_profiles.items():
        print(f"  {phase_name}: vel={profile.velocity_mean:.3f} ± {profile.velocity_std:.3f}")
