"""Phase-aware constraint enforcer for javelin throw tracking.

Phase 2: Applies phase-specific constraints to improve tracking accuracy
by using learned elite patterns for each throw phase.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .phase_specific_model import (
    PhaseSpecificModel,
    ThrowPhase,
    JointPhaseProfile,
    PhaseConstraints,
    PhaseTransitionProfile,
    get_phase_model,
    init_phase_model,
    LANDMARKS,
)

logger = logging.getLogger(__name__)

LandmarkTuple = Tuple[float, float, float, float]


@dataclass
class PhaseValidationResult:
    """Result of phase-aware validation for a frame."""
    phase: str
    phase_confidence: float
    is_valid: bool
    violations: List[str] = field(default_factory=list)
    corrections_applied: int = 0
    joint_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class TransitionEvent:
    """Detected phase transition event."""
    frame_idx: int
    from_phase: str
    to_phase: str
    confidence: float
    trigger_velocity: float


class PhaseAwareEnforcer:
    """Enforces phase-specific constraints on pose landmarks."""

    def __init__(
        self,
        model: Optional[PhaseSpecificModel] = None,
        fps: float = 30.0,
        correction_strength: float = 0.3,
        velocity_tolerance: float = 2.5,
        position_tolerance: float = 2.0,
    ):
        """Initialize the enforcer.

        Args:
            model: Phase-specific model to use
            fps: Video frame rate
            correction_strength: How strongly to apply corrections (0-1)
            velocity_tolerance: Std deviations for velocity bounds
            position_tolerance: Std deviations for position bounds
        """
        self.model = model
        if self.model is None:
            self.model = get_phase_model()
            if self.model is None:
                self.model = init_phase_model()

        self.fps = fps
        self.correction_strength = correction_strength
        self.velocity_tolerance = velocity_tolerance
        self.position_tolerance = position_tolerance

        # State tracking
        self.current_phase = "approach"
        self.phase_start_frame = 0
        self.frame_count = 0

        self._prev_landmarks: Optional[List[LandmarkTuple]] = None
        self._velocity_history: Dict[str, List[float]] = {j: [] for j in LANDMARKS.keys()}
        self._max_history = 10

        # Statistics
        self.violations_count = 0
        self.corrections_count = 0
        self.transitions: List[TransitionEvent] = []

    def _compute_velocities(
        self,
        landmarks: List[LandmarkTuple],
    ) -> Dict[str, float]:
        """Compute joint velocities from current and previous landmarks."""
        velocities = {}

        if self._prev_landmarks is None:
            return velocities

        dt = 1.0 / self.fps

        for joint_name, idx in LANDMARKS.items():
            if idx >= len(landmarks) or idx >= len(self._prev_landmarks):
                continue

            curr = landmarks[idx]
            prev = self._prev_landmarks[idx]

            if curr[3] < 0.3 or prev[3] < 0.3:
                continue

            diff = np.array([curr[0] - prev[0], curr[1] - prev[1], curr[2] - prev[2]])
            speed = np.linalg.norm(diff) / dt
            velocities[joint_name] = float(speed)

            # Update history
            self._velocity_history[joint_name].append(speed)
            if len(self._velocity_history[joint_name]) > self._max_history:
                self._velocity_history[joint_name].pop(0)

        return velocities

    def _get_smoothed_velocity(self, joint_name: str) -> float:
        """Get smoothed velocity for a joint."""
        history = self._velocity_history.get(joint_name, [])
        if not history:
            return 0.0
        # Exponential weighting
        weights = np.exp(np.linspace(-1, 0, len(history)))
        weights /= weights.sum()
        return float(np.average(history, weights=weights))

    def _detect_phase_transition(
        self,
        velocities: Dict[str, float],
    ) -> Optional[str]:
        """Detect if a phase transition should occur.

        Uses velocity trends and minimum durations to avoid
        premature transitions.
        """
        if not self.model or not self.model.transitions:
            return None

        current = ThrowPhase(self.current_phase) if self.current_phase in [p.value for p in ThrowPhase] else None
        if current is None:
            return None

        wrist_vel = self._get_smoothed_velocity("right_wrist") or self._get_smoothed_velocity("left_wrist") or 0.0
        wrist_history = self._velocity_history.get("right_wrist") or self._velocity_history.get("left_wrist") or []

        # Compute velocity trend (is it increasing or decreasing?)
        velocity_trend = 0.0
        if len(wrist_history) >= 3:
            recent = wrist_history[-3:]
            if len(recent) >= 2:
                velocity_trend = recent[-1] - recent[0]  # Positive = increasing

        frames_in_phase = self.frame_count - self.phase_start_frame

        # Phase-specific minimum durations (based on elite data)
        # Use model phase durations if available, but cap at reasonable limits
        approach_min = 3.0  # Default 3s minimum
        if self.model and "approach" in self.model.phase_durations:
            approach_dur = self.model.phase_durations["approach"]
            # Use 25% of mean as minimum (approach varies widely)
            mean_s = approach_dur.get("mean_ms", 3000) / 1000.0
            approach_min = min(5.0, max(2.0, mean_s * 0.25))  # Cap at 2-5 seconds

        min_durations = {
            "approach": int(self.fps * approach_min),  # Dynamic based on model
            "wind_up": int(self.fps * 0.05),           # At least 50ms in wind-up
            "release": int(self.fps * 0.03),           # At least 30ms in release
            "follow_through": int(self.fps * 0.1),     # At least 100ms in follow-through
        }

        min_frames = min_durations.get(self.current_phase, 3)
        if frames_in_phase < min_frames:
            return None

        # Get phase durations from model for better thresholds
        phase_dur = self.model.phase_durations.get(self.current_phase, {})
        expected_duration_ms = phase_dur.get("mean_ms", 1000)
        expected_frames = int(expected_duration_ms / (1000.0 / self.fps))

        for trans in self.model.transitions:
            if trans.from_phase != current:
                continue

            # Dynamic threshold based on velocity history
            base_threshold = trans.velocity_threshold
            direction = trans.velocity_direction

            # Approach -> Wind-up: Look for significant velocity increase
            if current == ThrowPhase.APPROACH:
                # Need sustained velocity increase above baseline AND high absolute velocity
                if len(wrist_history) >= 5:
                    baseline = np.mean(wrist_history[:min(5, len(wrist_history))]) if len(wrist_history) > 0 else 0.1
                    current_avg = np.mean(wrist_history[-3:])

                    # Transition when:
                    # 1. Velocity is at least 3x baseline (or 4x if baseline is very low)
                    # 2. Velocity trend is strongly positive
                    # 3. Absolute velocity is above minimum threshold (0.5)
                    multiplier = 4.0 if baseline < 0.2 else 3.0
                    if current_avg > max(baseline * multiplier, 0.5) and velocity_trend > 0.1:
                        return trans.to_phase.value

            # Wind-up -> Release: Look for rapid acceleration
            elif current == ThrowPhase.WIND_UP:
                # Need sharp velocity spike
                if wrist_vel > 2.0 and velocity_trend > 0.5:  # Rapid increase
                    return trans.to_phase.value

            # Release -> Follow-through: Look for velocity peak and decline
            elif current == ThrowPhase.RELEASE:
                # Need velocity to start declining from peak
                if velocity_trend < -0.5 and wrist_vel < 5.0:  # Decelerating
                    return trans.to_phase.value

        return None

    def _validate_velocity(
        self,
        joint_name: str,
        velocity: float,
        phase: str,
    ) -> Tuple[bool, float, str]:
        """Validate a joint velocity against phase-specific bounds.

        Returns:
            (is_valid, score, violation_message)
        """
        if not self.model or joint_name not in self.model.joint_profiles:
            return True, 1.0, ""

        profile = self.model.joint_profiles[joint_name].get(phase)
        if profile is None or profile.n_samples == 0:
            return True, 1.0, ""

        # Check against bounds
        lower = max(0, profile.velocity_mean - self.velocity_tolerance * profile.velocity_std)
        upper = profile.velocity_mean + self.velocity_tolerance * profile.velocity_std

        if velocity < lower:
            score = velocity / lower if lower > 0 else 0.5
            return False, score, f"{joint_name} velocity {velocity:.3f} below expected {lower:.3f}"
        elif velocity > upper:
            score = upper / velocity if velocity > 0 else 0.5
            return False, score, f"{joint_name} velocity {velocity:.3f} above expected {upper:.3f}"

        # Compute score based on distance from mean
        if profile.velocity_std > 0:
            z_score = abs(velocity - profile.velocity_mean) / profile.velocity_std
            score = max(0, 1.0 - z_score / self.velocity_tolerance)
        else:
            score = 1.0

        return True, score, ""

    def _validate_position(
        self,
        joint_name: str,
        position: np.ndarray,
        phase: str,
    ) -> Tuple[bool, float, str]:
        """Validate a joint position against phase-specific bounds."""
        if not self.model or joint_name not in self.model.joint_profiles:
            return True, 1.0, ""

        profile = self.model.joint_profiles[joint_name].get(phase)
        if profile is None or profile.n_samples == 0:
            return True, 1.0, ""

        # Check each dimension
        violations = []
        scores = []

        for dim, dim_name in enumerate(["x", "y", "z"]):
            mean = profile.position_mean[dim]
            std = profile.position_std[dim]

            lower = mean - self.position_tolerance * std
            upper = mean + self.position_tolerance * std

            if position[dim] < lower or position[dim] > upper:
                violations.append(f"{joint_name}.{dim_name}")

            if std > 0:
                z_score = abs(position[dim] - mean) / std
                scores.append(max(0, 1.0 - z_score / self.position_tolerance))
            else:
                scores.append(1.0)

        is_valid = len(violations) == 0
        avg_score = float(np.mean(scores))
        violation_msg = f"{joint_name} position out of bounds: {violations}" if violations else ""

        return is_valid, avg_score, violation_msg

    def _apply_velocity_correction(
        self,
        landmarks: List[LandmarkTuple],
        joint_name: str,
        current_velocity: float,
        expected_velocity: float,
    ) -> List[LandmarkTuple]:
        """Apply correction to bring velocity closer to expected."""
        if self._prev_landmarks is None:
            return landmarks

        idx = LANDMARKS.get(joint_name)
        if idx is None or idx >= len(landmarks):
            return landmarks

        curr = landmarks[idx]
        prev = self._prev_landmarks[idx]

        if curr[3] < 0.3 or prev[3] < 0.3:
            return landmarks

        # Compute correction factor
        if current_velocity > 0:
            ratio = expected_velocity / current_velocity
            # Limit correction strength
            ratio = 1.0 + (ratio - 1.0) * self.correction_strength
            ratio = np.clip(ratio, 0.5, 2.0)
        else:
            return landmarks

        # Apply correction to position
        diff = np.array([curr[0] - prev[0], curr[1] - prev[1], curr[2] - prev[2]])
        corrected_diff = diff * ratio

        new_pos = [
            prev[0] + corrected_diff[0],
            prev[1] + corrected_diff[1],
            prev[2] + corrected_diff[2],
        ]

        # Create new landmark with reduced confidence
        corrected = list(landmarks)
        corrected[idx] = (new_pos[0], new_pos[1], new_pos[2], curr[3] * 0.9)

        return corrected

    def _apply_position_correction(
        self,
        landmarks: List[LandmarkTuple],
        joint_name: str,
        phase: str,
    ) -> List[LandmarkTuple]:
        """Apply position correction based on phase expectations."""
        if not self.model or joint_name not in self.model.joint_profiles:
            return landmarks

        profile = self.model.joint_profiles[joint_name].get(phase)
        if profile is None or profile.n_samples == 0:
            return landmarks

        idx = LANDMARKS.get(joint_name)
        if idx is None or idx >= len(landmarks):
            return landmarks

        curr = landmarks[idx]
        if curr[3] < 0.3:
            return landmarks

        position = np.array([curr[0], curr[1], curr[2]])

        # Pull position toward expected mean
        correction = (profile.position_mean - position) * self.correction_strength * 0.5

        new_pos = position + correction

        corrected = list(landmarks)
        corrected[idx] = (float(new_pos[0]), float(new_pos[1]), float(new_pos[2]), curr[3] * 0.95)

        return corrected

    def process_frame(
        self,
        landmarks: List[LandmarkTuple],
        frame_idx: int = 0,
    ) -> Tuple[List[LandmarkTuple], PhaseValidationResult]:
        """Process a frame with phase-aware validation and correction.

        Args:
            landmarks: 33 landmark tuples
            frame_idx: Frame index

        Returns:
            (corrected_landmarks, validation_result)
        """
        corrected = list(landmarks)

        result = PhaseValidationResult(
            phase=self.current_phase,
            phase_confidence=0.8,
            is_valid=True,
        )

        # Compute velocities
        velocities = self._compute_velocities(corrected)

        # Detect phase transition
        new_phase = self._detect_phase_transition(velocities)
        if new_phase and new_phase != self.current_phase:
            wrist_vel = velocities.get("right_wrist") or velocities.get("left_wrist") or 0.0

            self.transitions.append(TransitionEvent(
                frame_idx=self.frame_count,
                from_phase=self.current_phase,
                to_phase=new_phase,
                confidence=0.8,
                trigger_velocity=wrist_vel,
            ))

            logger.debug(
                "Phase transition at frame %d: %s -> %s (wrist_vel=%.3f)",
                self.frame_count, self.current_phase, new_phase, wrist_vel
            )

            self.current_phase = new_phase
            self.phase_start_frame = self.frame_count

        result.phase = self.current_phase

        # Validate velocities
        for joint_name, velocity in velocities.items():
            is_valid, score, violation = self._validate_velocity(
                joint_name, velocity, self.current_phase
            )
            result.joint_scores[joint_name] = score

            if not is_valid:
                result.violations.append(violation)
                self.violations_count += 1

                # Get expected velocity for correction
                profile = self.model.joint_profiles.get(joint_name, {}).get(self.current_phase)
                if profile and profile.n_samples > 0:
                    expected = profile.velocity_mean
                    corrected = self._apply_velocity_correction(
                        corrected, joint_name, velocity, expected
                    )
                    result.corrections_applied += 1
                    self.corrections_count += 1

        # Validate positions for key joints
        for joint_name in ["right_wrist", "right_elbow", "right_shoulder"]:
            idx = LANDMARKS.get(joint_name)
            if idx is None or idx >= len(corrected):
                continue

            lm = corrected[idx]
            if lm[3] < 0.3:
                continue

            position = np.array([lm[0], lm[1], lm[2]])
            is_valid, score, violation = self._validate_position(
                joint_name, position, self.current_phase
            )

            if joint_name not in result.joint_scores:
                result.joint_scores[joint_name] = score
            else:
                result.joint_scores[joint_name] = (result.joint_scores[joint_name] + score) / 2

            if not is_valid:
                result.violations.append(violation)
                corrected = self._apply_position_correction(
                    corrected, joint_name, self.current_phase
                )
                result.corrections_applied += 1
                self.corrections_count += 1

        result.is_valid = len(result.violations) == 0

        # Compute overall phase confidence
        if result.joint_scores:
            result.phase_confidence = float(np.mean(list(result.joint_scores.values())))

        # Update state
        self._prev_landmarks = list(corrected)
        self.frame_count += 1

        return corrected, result

    def get_phase_summary(self) -> Dict:
        """Get summary of phase detection and enforcement."""
        phase_counts = {}
        for trans in self.transitions:
            phase_counts[trans.to_phase] = phase_counts.get(trans.to_phase, 0) + 1

        return {
            "current_phase": self.current_phase,
            "total_frames": self.frame_count,
            "transitions": len(self.transitions),
            "violations": self.violations_count,
            "corrections": self.corrections_count,
            "phase_counts": phase_counts,
            "transition_events": [
                {
                    "frame": t.frame_idx,
                    "from": t.from_phase,
                    "to": t.to_phase,
                    "velocity": t.trigger_velocity,
                }
                for t in self.transitions
            ],
        }

    def reset(self):
        """Reset enforcer state."""
        self.current_phase = "approach"
        self.phase_start_frame = 0
        self.frame_count = 0
        self._prev_landmarks = None
        self._velocity_history = {j: [] for j in LANDMARKS.keys()}
        self.violations_count = 0
        self.corrections_count = 0
        self.transitions.clear()


def create_phase_enforcer(fps: float = 30.0) -> PhaseAwareEnforcer:
    """Factory function to create configured phase enforcer."""
    return PhaseAwareEnforcer(
        fps=fps,
        correction_strength=0.3,
        velocity_tolerance=2.5,
        position_tolerance=2.0,
    )


if __name__ == "__main__":
    import json

    logging.basicConfig(level=logging.INFO)

    poses_dir = Path("/Applications/throws_tracker/data/biomechanics/elite_database/poses")
    test_file = poses_dir / "standing-javelin-throw-50m-ytshorts.savetube.vip.json"

    print(f"Testing phase-aware enforcer with: {test_file.name}")

    with open(test_file, "r") as f:
        data = json.load(f)

    landmarks = data.get("landmarks", [])
    fps = data.get("fps", 30.0)

    print(f"  Frames: {len(landmarks)}, FPS: {fps}")

    # Process with phase-aware enforcer
    enforcer = create_phase_enforcer(fps)
    corrected_sequence = []

    for i, frame_lms in enumerate(landmarks):
        corrected, result = enforcer.process_frame(frame_lms, i)
        corrected_sequence.append(corrected)

    summary = enforcer.get_phase_summary()

    print(f"\nPhase-Aware Enforcement Summary:")
    print(f"  Total frames: {summary['total_frames']}")
    print(f"  Transitions: {summary['transitions']}")
    print(f"  Violations detected: {summary['violations']}")
    print(f"  Corrections applied: {summary['corrections']}")
    print(f"  Final phase: {summary['current_phase']}")

    print(f"\n  Phase transitions:")
    for event in summary['transition_events'][:10]:
        print(f"    Frame {event['frame']}: {event['from']} -> {event['to']} (vel={event['velocity']:.3f})")
