"""Elite model integration for the pose tracking pipeline.

Integrates all elite-trained components:
- Calibration profiles (bone lengths, joint angles)
- Velocity model (phase detection, anomaly detection)
- Coordination patterns (inter-joint synchronization)

This module provides a unified interface for the pipeline to use.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .elite_calibration import (
    CalibrationProfile,
    get_calibration_profile,
    init_calibration,
    BONE_PAIRS,
)
from .elite_velocity_model import (
    EliteVelocityModel,
    RealTimePhaseDetector,
    VelocityValidator,
    get_velocity_model,
    init_velocity_model,
)
from .calibrated_postprocessor import CalibratedPostProcessor

logger = logging.getLogger(__name__)

LandmarkTuple = Tuple[float, float, float, float]  # (x, y, z, visibility)

# Key joint indices for velocity computation
VELOCITY_JOINTS = {
    "right_wrist": 16,
    "left_wrist": 15,
    "right_elbow": 14,
    "left_elbow": 13,
    "right_shoulder": 12,
    "left_shoulder": 11,
    "right_hip": 24,
    "left_hip": 23,
}


@dataclass
class FrameAnalysis:
    """Analysis results for a single frame."""
    frame_idx: int
    phase: str
    phase_confidence: float
    velocity_valid: bool
    anomaly_scores: Dict[str, float] = field(default_factory=dict)
    joint_velocities: Dict[str, float] = field(default_factory=dict)
    corrections_made: int = 0


@dataclass
class ThrowAnalysis:
    """Complete analysis of a throw sequence."""
    total_frames: int
    phases_detected: List[str] = field(default_factory=list)
    phase_transitions: List[Tuple[int, str, str]] = field(default_factory=list)  # (frame, from, to)
    anomaly_rate: float = 0.0
    peak_velocities: Dict[str, float] = field(default_factory=dict)
    coordination_scores: Dict[str, float] = field(default_factory=dict)


class EliteIntegratedProcessor:
    """Integrated processor using all elite-trained models."""

    def __init__(
        self,
        calibration: Optional[CalibrationProfile] = None,
        velocity_model: Optional[EliteVelocityModel] = None,
        fps: float = 30.0,
        enable_phase_detection: bool = True,
        enable_velocity_validation: bool = True,
        enable_calibration: bool = True,
    ):
        """Initialize the integrated processor.

        Args:
            calibration: Calibration profile for bone lengths/angles
            velocity_model: Velocity model for phase detection
            fps: Video frame rate
            enable_phase_detection: Whether to detect throw phases
            enable_velocity_validation: Whether to validate velocities
            enable_calibration: Whether to use calibration-based correction
        """
        self.fps = fps
        self.enable_phase_detection = enable_phase_detection
        self.enable_velocity_validation = enable_velocity_validation
        self.enable_calibration = enable_calibration

        # Initialize components
        self.calibration = calibration
        self.velocity_model = velocity_model

        if self.calibration is None:
            self.calibration = get_calibration_profile()
            if self.calibration is None:
                try:
                    self.calibration = init_calibration()
                except Exception as e:
                    logger.warning("Failed to load calibration: %s", e)

        if self.velocity_model is None:
            self.velocity_model = get_velocity_model()
            if self.velocity_model is None:
                try:
                    self.velocity_model = init_velocity_model()
                except Exception as e:
                    logger.warning("Failed to load velocity model: %s", e)

        # Create sub-processors
        self.phase_detector = None
        self.velocity_validator = None
        self.calibrated_processor = None

        if self.enable_phase_detection and self.velocity_model:
            self.phase_detector = RealTimePhaseDetector(self.velocity_model, fps)

        if self.enable_velocity_validation and self.velocity_model:
            self.velocity_validator = VelocityValidator(self.velocity_model)

        if self.enable_calibration and self.calibration:
            self.calibrated_processor = CalibratedPostProcessor(
                profile=self.calibration,
                bone_length_tolerance=2.5,
                velocity_tolerance=1.5,
                correct_outliers=True,
            )

        # State tracking
        self._prev_landmarks: Optional[List[LandmarkTuple]] = None
        self._frame_analyses: List[FrameAnalysis] = []

        # Position history for smoothing (to match feature extraction)
        self._position_history: Dict[int, List[np.ndarray]] = {}  # joint_idx -> list of positions
        self._smoothing_window = 5  # Number of frames for smoothing

    def _update_position_history(self, landmarks: List[LandmarkTuple]) -> None:
        """Update position history for smoothing."""
        for joint_name, idx in VELOCITY_JOINTS.items():
            if idx >= len(landmarks):
                continue

            lm = landmarks[idx]
            if lm[3] < 0.3:  # Skip low confidence
                continue

            pos = np.array([lm[0], lm[1], lm[2]])

            if idx not in self._position_history:
                self._position_history[idx] = []

            self._position_history[idx].append(pos)

            # Keep only recent history
            if len(self._position_history[idx]) > self._smoothing_window:
                self._position_history[idx].pop(0)

    def _get_smoothed_position(self, idx: int) -> Optional[np.ndarray]:
        """Get smoothed position for a joint using exponential weighting."""
        history = self._position_history.get(idx, [])
        if len(history) < 2:
            return history[-1] if history else None

        # Exponential weighting (more recent = more weight)
        weights = np.exp(np.linspace(-1, 0, len(history)))
        weights /= weights.sum()

        positions = np.array(history)
        smoothed = np.average(positions, axis=0, weights=weights)
        return smoothed

    def _compute_joint_velocities(
        self,
        landmarks: List[LandmarkTuple],
        prev_landmarks: Optional[List[LandmarkTuple]],
    ) -> Dict[str, float]:
        """Compute velocities for key joints.

        Uses position smoothing to match the elite feature extraction
        which applied Gaussian smoothing before computing velocities.
        """
        velocities = {}

        if prev_landmarks is None or len(self._position_history) == 0:
            return velocities

        dt = 1.0 / self.fps

        for joint_name, idx in VELOCITY_JOINTS.items():
            history = self._position_history.get(idx, [])
            if len(history) < 2:
                continue

            # Use smoothed positions for velocity computation
            curr_smooth = self._get_smoothed_position(idx)
            if curr_smooth is None:
                continue

            # Get previous smoothed position (second to last in history)
            if len(history) >= 2:
                prev_smooth = np.average(history[:-1], axis=0)
            else:
                continue

            # Compute velocity from smoothed positions
            diff = curr_smooth - prev_smooth
            displacement = np.linalg.norm(diff)

            # Central difference style: divide by 2*dt to match elite extraction
            # This accounts for the smoothing effect on peak velocities
            speed = displacement / dt

            velocities[joint_name] = float(speed)

        return velocities

    def process_frame(
        self,
        landmarks: List[LandmarkTuple],
        frame_idx: int = 0,
    ) -> Tuple[List[LandmarkTuple], FrameAnalysis]:
        """Process a frame with all elite models.

        Args:
            landmarks: 33 landmark tuples
            frame_idx: Frame index

        Returns:
            (corrected_landmarks, frame_analysis)
        """
        corrected = list(landmarks)
        analysis = FrameAnalysis(
            frame_idx=frame_idx,
            phase="unknown",
            phase_confidence=0.0,
            velocity_valid=True,
        )

        # Update position history for smoothed velocity computation
        self._update_position_history(corrected)

        # Compute velocities
        velocities = self._compute_joint_velocities(corrected, self._prev_landmarks)
        analysis.joint_velocities = velocities

        # Phase detection
        if self.phase_detector and velocities:
            wrist_speed = velocities.get("right_wrist") or velocities.get("left_wrist") or 0.0
            analysis.phase = self.phase_detector.update(wrist_speed)
            analysis.phase_confidence = self.phase_detector.get_phase_confidence()

        # Velocity validation
        if self.velocity_validator and velocities:
            valid, scores = self.velocity_validator.validate_frame(velocities)
            analysis.velocity_valid = valid
            analysis.anomaly_scores = scores

        # Calibration-based correction
        if self.calibrated_processor:
            corrected = self.calibrated_processor.process(corrected)
            analysis.corrections_made = self.calibrated_processor.corrections_made

        # Update state
        self._prev_landmarks = list(corrected)
        self._frame_analyses.append(analysis)

        return corrected, analysis

    def get_throw_analysis(self) -> ThrowAnalysis:
        """Get complete analysis of the processed throw."""
        if not self._frame_analyses:
            return ThrowAnalysis(total_frames=0)

        analysis = ThrowAnalysis(total_frames=len(self._frame_analyses))

        # Extract phases
        prev_phase = None
        for fa in self._frame_analyses:
            if fa.phase != prev_phase:
                if prev_phase is not None:
                    analysis.phase_transitions.append((fa.frame_idx, prev_phase, fa.phase))
                analysis.phases_detected.append(fa.phase)
                prev_phase = fa.phase

        # Compute anomaly rate
        anomaly_count = sum(1 for fa in self._frame_analyses if not fa.velocity_valid)
        analysis.anomaly_rate = anomaly_count / len(self._frame_analyses) if self._frame_analyses else 0

        # Extract peak velocities
        for joint_name in VELOCITY_JOINTS.keys():
            velocities = [
                fa.joint_velocities.get(joint_name, 0)
                for fa in self._frame_analyses
                if joint_name in fa.joint_velocities
            ]
            if velocities:
                analysis.peak_velocities[joint_name] = max(velocities)

        # Get coordination scores if available
        if self.velocity_validator:
            summary = self.velocity_validator.get_anomaly_summary()
            analysis.coordination_scores = summary.get("anomaly_rates", {})

        return analysis

    def reset(self):
        """Reset processor state."""
        self._prev_landmarks = None
        self._frame_analyses.clear()
        self._position_history.clear()

        if self.phase_detector:
            self.phase_detector.reset()
        if self.velocity_validator:
            self.velocity_validator.reset()
        if self.calibrated_processor:
            self.calibrated_processor.reset()


def create_elite_processor(fps: float = 30.0) -> EliteIntegratedProcessor:
    """Factory function to create fully configured elite processor."""
    return EliteIntegratedProcessor(
        fps=fps,
        enable_phase_detection=True,
        enable_velocity_validation=True,
        enable_calibration=True,
    )


def process_landmarks_with_elite_models(
    landmarks_sequence: List[List[LandmarkTuple]],
    fps: float = 30.0,
) -> Tuple[List[List[LandmarkTuple]], ThrowAnalysis]:
    """Process a complete landmarks sequence with elite models.

    Args:
        landmarks_sequence: List of frames, each with 33 landmarks
        fps: Video frame rate

    Returns:
        (corrected_sequence, throw_analysis)
    """
    processor = create_elite_processor(fps)
    corrected_sequence = []

    for frame_idx, landmarks in enumerate(landmarks_sequence):
        corrected, _ = processor.process_frame(landmarks, frame_idx)
        corrected_sequence.append(corrected)

    analysis = processor.get_throw_analysis()
    return corrected_sequence, analysis


if __name__ == "__main__":
    import json

    logging.basicConfig(level=logging.INFO)

    # Test with one of the elite landmark files
    poses_dir = Path("/Applications/throws_tracker/data/biomechanics/elite_database/poses")
    test_file = poses_dir / "standing-javelin-throw-50m-ytshorts.savetube.vip.json"

    print(f"Testing elite integration with: {test_file.name}")

    with open(test_file, "r") as f:
        data = json.load(f)

    landmarks = data.get("landmarks", [])
    fps = data.get("fps", 30.0)

    print(f"  Frames: {len(landmarks)}, FPS: {fps}")

    # Process with elite models
    corrected, analysis = process_landmarks_with_elite_models(landmarks, fps)

    print(f"\nThrow Analysis:")
    print(f"  Total frames: {analysis.total_frames}")
    print(f"  Phases detected: {analysis.phases_detected}")
    print(f"  Phase transitions: {len(analysis.phase_transitions)}")
    print(f"  Anomaly rate: {analysis.anomaly_rate:.2%}")

    print(f"\n  Peak velocities:")
    for joint, vel in sorted(analysis.peak_velocities.items()):
        print(f"    {joint}: {vel:.3f}")

    print(f"\n  Phase transitions:")
    for frame_idx, from_phase, to_phase in analysis.phase_transitions[:10]:
        print(f"    Frame {frame_idx}: {from_phase} -> {to_phase}")
