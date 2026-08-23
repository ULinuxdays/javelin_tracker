"""Elite velocity and coordination model for javelin throws.

Phase 1 completion: Builds a comprehensive biomechanical model from elite data
that can be used for:
- Real-time phase detection
- Velocity anomaly detection
- Coordination pattern validation
- Tracking confidence adjustment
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


@dataclass
class VelocityBounds:
    """Expected velocity bounds for a joint."""
    min_speed: float
    max_speed: float
    mean_speed: float
    std_speed: float

    def is_within_bounds(self, speed: float, tolerance: float = 2.5) -> bool:
        """Check if speed is within expected range (mean ± tolerance * std)."""
        lower = max(0, self.mean_speed - tolerance * self.std_speed)
        upper = self.mean_speed + tolerance * self.std_speed
        return lower <= speed <= upper

    def anomaly_score(self, speed: float) -> float:
        """Return anomaly score (0 = normal, higher = more anomalous)."""
        if self.std_speed < 1e-6:
            return 0.0
        z_score = abs(speed - self.mean_speed) / self.std_speed
        return max(0, z_score - 1.0)  # Only penalize if > 1 std away


@dataclass
class PhaseProfile:
    """Profile for a throw phase."""
    name: str
    avg_duration_ms: float
    min_duration_ms: float
    max_duration_ms: float
    std_duration_ms: float

    # Velocity characteristics
    velocity_bounds: Dict[str, VelocityBounds] = field(default_factory=dict)

    # Entry/exit velocity thresholds (for phase detection)
    entry_velocity_threshold: float = 0.0
    exit_velocity_threshold: float = 0.0


@dataclass
class CoordinationProfile:
    """Expected coordination between joints."""
    joint1: str
    joint2: str
    expected_correlation: float
    correlation_tolerance: float
    expected_sync_score: float


@dataclass
class EliteVelocityModel:
    """Complete velocity and coordination model based on elite throws."""

    # Phase profiles
    phases: Dict[str, PhaseProfile] = field(default_factory=dict)

    # Joint velocity bounds (overall)
    velocity_bounds: Dict[str, VelocityBounds] = field(default_factory=dict)

    # Coordination patterns
    coordination: List[CoordinationProfile] = field(default_factory=list)

    # Peak velocity expectations
    peak_velocities: Dict[str, VelocityBounds] = field(default_factory=dict)

    # Derived thresholds for phase detection
    release_velocity_threshold: float = 0.0  # Velocity above this indicates release phase

    def get_phase_from_velocity(self, wrist_speed: float, prev_phase: Optional[str] = None) -> str:
        """Estimate current phase from wrist velocity."""
        if wrist_speed > self.release_velocity_threshold:
            return "release"
        elif prev_phase == "release" and wrist_speed < self.release_velocity_threshold * 0.5:
            return "follow_through"
        elif prev_phase in (None, "approach") and wrist_speed > self.release_velocity_threshold * 0.3:
            return "wind_up"
        elif prev_phase == "wind_up" and wrist_speed < self.release_velocity_threshold * 0.3:
            return "approach"
        return prev_phase or "approach"

    def validate_velocity(self, joint: str, speed: float) -> Tuple[bool, float]:
        """Validate a joint velocity against expected bounds.

        Returns:
            (is_valid, anomaly_score)
        """
        bounds = self.velocity_bounds.get(joint)
        if bounds is None:
            return True, 0.0

        is_valid = bounds.is_within_bounds(speed)
        anomaly = bounds.anomaly_score(speed)
        return is_valid, anomaly

    def validate_peak_velocity(self, joint: str, peak_speed: float) -> Tuple[bool, float]:
        """Validate a joint's peak velocity against expected bounds."""
        bounds = self.peak_velocities.get(joint)
        if bounds is None:
            return True, 0.0

        is_valid = bounds.is_within_bounds(peak_speed, tolerance=3.0)  # More tolerant for peaks
        anomaly = bounds.anomaly_score(peak_speed)
        return is_valid, anomaly

    def validate_coordination(
        self,
        joint1_speeds: np.ndarray,
        joint2_speeds: np.ndarray,
        joint1_name: str,
        joint2_name: str,
    ) -> Tuple[bool, float]:
        """Validate coordination between two joints.

        Returns:
            (is_valid, deviation_score)
        """
        # Find matching coordination profile
        profile = None
        for cp in self.coordination:
            if (cp.joint1 == joint1_name and cp.joint2 == joint2_name) or \
               (cp.joint1 == joint2_name and cp.joint2 == joint1_name):
                profile = cp
                break

        if profile is None:
            return True, 0.0

        # Compute correlation
        if len(joint1_speeds) < 5 or len(joint2_speeds) < 5:
            return True, 0.0

        s1 = (joint1_speeds - np.mean(joint1_speeds)) / (np.std(joint1_speeds) + 1e-8)
        s2 = (joint2_speeds - np.mean(joint2_speeds)) / (np.std(joint2_speeds) + 1e-8)

        correlation = float(np.corrcoef(s1, s2)[0, 1])
        if not np.isfinite(correlation):
            return True, 0.0

        deviation = abs(correlation - profile.expected_correlation)
        is_valid = deviation <= profile.correlation_tolerance
        deviation_score = max(0, deviation - profile.correlation_tolerance) / 0.1  # Normalize

        return is_valid, deviation_score


def load_aggregate_profile(filepath: Path) -> Dict:
    """Load the aggregate elite profile."""
    with open(filepath, "r") as f:
        return json.load(f)


def build_velocity_model(aggregate_profile: Dict) -> EliteVelocityModel:
    """Build velocity model from aggregate elite profile."""
    model = EliteVelocityModel()

    stats = aggregate_profile.get("stats", {})
    phase_timing = aggregate_profile.get("phase_timing", {})
    coordination = aggregate_profile.get("coordination", {})

    # Build phase profiles
    for phase_name, timing in phase_timing.items():
        model.phases[phase_name] = PhaseProfile(
            name=phase_name,
            avg_duration_ms=timing.get("avg_duration_ms", 0),
            min_duration_ms=timing.get("min_duration_ms", 0),
            max_duration_ms=timing.get("max_duration_ms", 0),
            std_duration_ms=timing.get("std_duration_ms", 0),
        )

    # Build velocity bounds for key joints
    joint_speed_stats = {
        "right_wrist": stats.get("wrist_peak_speed"),
        "left_wrist": stats.get("wrist_peak_speed"),  # Use same for both
        "right_elbow": stats.get("elbow_peak_speed"),
        "left_elbow": stats.get("elbow_peak_speed"),
        "right_shoulder": stats.get("shoulder_peak_speed"),
        "left_shoulder": stats.get("shoulder_peak_speed"),
    }

    for joint, stat in joint_speed_stats.items():
        if stat:
            model.velocity_bounds[joint] = VelocityBounds(
                min_speed=stat.get("min", 0),
                max_speed=stat.get("max", 10),
                mean_speed=stat.get("mean", 0),
                std_speed=stat.get("std", 1),
            )
            model.peak_velocities[joint] = VelocityBounds(
                min_speed=stat.get("min", 0),
                max_speed=stat.get("max", 10),
                mean_speed=stat.get("mean", 0),
                std_speed=stat.get("std", 1),
            )

    # Build coordination profiles
    for pair_name, coord_stats in coordination.items():
        parts = pair_name.split("-")
        if len(parts) == 2:
            model.coordination.append(CoordinationProfile(
                joint1=parts[0],
                joint2=parts[1],
                expected_correlation=coord_stats.get("avg_correlation", 0.5),
                correlation_tolerance=max(0.1, coord_stats.get("std_correlation", 0.1) * 2),
                expected_sync_score=coord_stats.get("avg_sync_score", 0.5),
            ))

    # Set release velocity threshold based on peak speed stats
    wrist_peak = stats.get("wrist_peak_speed", {})
    if wrist_peak:
        # Release threshold is about 70% of mean peak speed
        model.release_velocity_threshold = wrist_peak.get("mean", 4.0) * 0.7

    return model


def save_velocity_model(model: EliteVelocityModel, filepath: Path) -> None:
    """Save velocity model to JSON."""
    output = {
        "phases": {
            name: {
                "name": p.name,
                "avg_duration_ms": p.avg_duration_ms,
                "min_duration_ms": p.min_duration_ms,
                "max_duration_ms": p.max_duration_ms,
                "std_duration_ms": p.std_duration_ms,
            }
            for name, p in model.phases.items()
        },
        "velocity_bounds": {
            name: {
                "min_speed": b.min_speed,
                "max_speed": b.max_speed,
                "mean_speed": b.mean_speed,
                "std_speed": b.std_speed,
            }
            for name, b in model.velocity_bounds.items()
        },
        "peak_velocities": {
            name: {
                "min_speed": b.min_speed,
                "max_speed": b.max_speed,
                "mean_speed": b.mean_speed,
                "std_speed": b.std_speed,
            }
            for name, b in model.peak_velocities.items()
        },
        "coordination": [
            {
                "joint1": c.joint1,
                "joint2": c.joint2,
                "expected_correlation": c.expected_correlation,
                "correlation_tolerance": c.correlation_tolerance,
                "expected_sync_score": c.expected_sync_score,
            }
            for c in model.coordination
        ],
        "release_velocity_threshold": model.release_velocity_threshold,
    }

    with open(filepath, "w") as f:
        json.dump(output, f, indent=2)

    logger.info("Saved velocity model to %s", filepath)


def load_velocity_model(filepath: Path) -> EliteVelocityModel:
    """Load velocity model from JSON."""
    with open(filepath, "r") as f:
        data = json.load(f)

    model = EliteVelocityModel()

    for name, p_data in data.get("phases", {}).items():
        model.phases[name] = PhaseProfile(
            name=p_data["name"],
            avg_duration_ms=p_data["avg_duration_ms"],
            min_duration_ms=p_data["min_duration_ms"],
            max_duration_ms=p_data["max_duration_ms"],
            std_duration_ms=p_data["std_duration_ms"],
        )

    for name, b_data in data.get("velocity_bounds", {}).items():
        model.velocity_bounds[name] = VelocityBounds(**b_data)

    for name, b_data in data.get("peak_velocities", {}).items():
        model.peak_velocities[name] = VelocityBounds(**b_data)

    for c_data in data.get("coordination", []):
        model.coordination.append(CoordinationProfile(**c_data))

    model.release_velocity_threshold = data.get("release_velocity_threshold", 2.0)

    return model


# Singleton for loaded model
_velocity_model: Optional[EliteVelocityModel] = None


def get_velocity_model() -> Optional[EliteVelocityModel]:
    """Get the loaded velocity model (singleton)."""
    return _velocity_model


def init_velocity_model(poses_dir: Optional[Path] = None) -> EliteVelocityModel:
    """Initialize velocity model from elite data.

    Args:
        poses_dir: Directory with elite pose data.
                   If None, uses default location.

    Returns:
        Loaded or created EliteVelocityModel
    """
    global _velocity_model

    if poses_dir is None:
        poses_dir = Path(__file__).parent.parent.parent.parent / "data" / "biomechanics" / "elite_database" / "poses"

    model_path = poses_dir / "velocity_model.json"
    aggregate_path = poses_dir / "elite_aggregate_profile.json"

    # Try to load existing model
    if model_path.exists():
        logger.info("Loading existing velocity model from %s", model_path)
        _velocity_model = load_velocity_model(model_path)
    elif aggregate_path.exists():
        # Build from aggregate profile
        logger.info("Building velocity model from aggregate profile...")
        aggregate = load_aggregate_profile(aggregate_path)
        _velocity_model = build_velocity_model(aggregate)
        save_velocity_model(_velocity_model, model_path)
    else:
        logger.warning("No elite data found; using default velocity model")
        _velocity_model = EliteVelocityModel()
        # Set reasonable defaults
        _velocity_model.release_velocity_threshold = 2.0
        for joint in ["right_wrist", "left_wrist", "right_elbow", "left_elbow"]:
            _velocity_model.velocity_bounds[joint] = VelocityBounds(
                min_speed=0.0, max_speed=6.0, mean_speed=2.0, std_speed=1.0
            )

    return _velocity_model


class RealTimePhaseDetector:
    """Real-time throw phase detection using velocity model."""

    def __init__(self, model: Optional[EliteVelocityModel] = None, fps: float = 30.0):
        self.model = model or get_velocity_model() or init_velocity_model()
        self.fps = fps

        # State
        self.current_phase = "approach"
        self.phase_start_frame = 0
        self.frame_count = 0
        self.velocity_history: List[float] = []
        self.max_history = 30  # 1 second at 30fps

    def update(self, wrist_speed: float) -> str:
        """Update phase detection with new wrist velocity.

        Args:
            wrist_speed: Current wrist speed (normalized units)

        Returns:
            Detected phase name
        """
        self.velocity_history.append(wrist_speed)
        if len(self.velocity_history) > self.max_history:
            self.velocity_history.pop(0)

        prev_phase = self.current_phase
        new_phase = self.model.get_phase_from_velocity(wrist_speed, prev_phase)

        if new_phase != prev_phase:
            logger.debug(
                "Phase transition: %s -> %s at frame %d (speed=%.3f)",
                prev_phase, new_phase, self.frame_count, wrist_speed
            )
            self.current_phase = new_phase
            self.phase_start_frame = self.frame_count

        self.frame_count += 1
        return self.current_phase

    def get_phase_confidence(self) -> float:
        """Get confidence in current phase detection."""
        if len(self.velocity_history) < 3:
            return 0.5

        recent_avg = np.mean(self.velocity_history[-5:])
        threshold = self.model.release_velocity_threshold

        if self.current_phase == "release":
            # High confidence if velocity is well above threshold
            return min(1.0, recent_avg / threshold)
        elif self.current_phase == "approach":
            # High confidence if velocity is well below threshold
            return min(1.0, 1.0 - (recent_avg / threshold) * 0.5)
        else:
            return 0.7  # Moderate confidence for transitional phases

    def reset(self):
        """Reset detector state."""
        self.current_phase = "approach"
        self.phase_start_frame = 0
        self.frame_count = 0
        self.velocity_history.clear()


class VelocityValidator:
    """Validates velocities and coordination against elite model."""

    def __init__(self, model: Optional[EliteVelocityModel] = None):
        self.model = model or get_velocity_model() or init_velocity_model()
        self.anomaly_counts: Dict[str, int] = {}
        self.total_validations = 0

    def validate_frame(
        self,
        joint_speeds: Dict[str, float],
    ) -> Tuple[bool, Dict[str, float]]:
        """Validate all joint speeds for a frame.

        Args:
            joint_speeds: Dict mapping joint names to speeds

        Returns:
            (all_valid, anomaly_scores_by_joint)
        """
        all_valid = True
        anomaly_scores = {}

        for joint, speed in joint_speeds.items():
            is_valid, score = self.model.validate_velocity(joint, speed)
            if not is_valid:
                all_valid = False
                self.anomaly_counts[joint] = self.anomaly_counts.get(joint, 0) + 1
            anomaly_scores[joint] = score

        self.total_validations += 1
        return all_valid, anomaly_scores

    def get_anomaly_summary(self) -> Dict:
        """Get summary of detected anomalies."""
        if self.total_validations == 0:
            return {"total_validations": 0, "anomaly_rates": {}}

        return {
            "total_validations": self.total_validations,
            "anomaly_rates": {
                joint: count / self.total_validations
                for joint, count in self.anomaly_counts.items()
            },
        }

    def reset(self):
        """Reset validation stats."""
        self.anomaly_counts.clear()
        self.total_validations = 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    poses_dir = Path("/Applications/throws_tracker/data/biomechanics/elite_database/poses")

    print("Building velocity model from elite data...")
    model = init_velocity_model(poses_dir)

    print(f"\nVelocity Model Summary:")
    print(f"  Phases: {list(model.phases.keys())}")
    print(f"  Velocity bounds for: {list(model.velocity_bounds.keys())}")
    print(f"  Coordination patterns: {len(model.coordination)}")
    print(f"  Release velocity threshold: {model.release_velocity_threshold:.3f}")

    print(f"\nPhase Timing:")
    for name, phase in model.phases.items():
        print(f"  {name}: {phase.avg_duration_ms:.1f}ms ± {phase.std_duration_ms:.1f}ms")

    print(f"\nVelocity Bounds:")
    for joint, bounds in model.velocity_bounds.items():
        print(f"  {joint}: {bounds.mean_speed:.3f} ± {bounds.std_speed:.3f} (range: {bounds.min_speed:.3f}-{bounds.max_speed:.3f})")

    print(f"\nCoordination Patterns:")
    for coord in model.coordination:
        print(f"  {coord.joint1} <-> {coord.joint2}: corr={coord.expected_correlation:.3f} ± {coord.correlation_tolerance:.3f}")

    print(f"\nModel saved to: {poses_dir / 'velocity_model.json'}")
