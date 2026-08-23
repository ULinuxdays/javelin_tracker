"""Elite-trained pose processing pipeline.

Combines all Phase 1 & 2 components into a unified pipeline:
- Calibration-based correction (bone lengths, joint angles)
- Phase detection (approach, wind-up, release, follow-through)
- Phase-specific constraints and validation
- Velocity-based anomaly detection
- Coordination pattern validation
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .elite_calibration import (
    CalibrationProfile,
    get_calibration_profile,
    init_calibration,
)
from .elite_velocity_model import (
    EliteVelocityModel,
    get_velocity_model,
    init_velocity_model,
)
from .phase_specific_model import (
    PhaseSpecificModel,
    get_phase_model,
    init_phase_model,
)
from .calibrated_postprocessor import CalibratedPostProcessor
from .phase_aware_enforcer import PhaseAwareEnforcer, PhaseValidationResult

logger = logging.getLogger(__name__)

LandmarkTuple = Tuple[float, float, float, float]


@dataclass
class EliteProcessingResult:
    """Complete result from elite-trained processing."""
    frame_idx: int

    # Corrected landmarks
    landmarks: List[LandmarkTuple]

    # Phase information
    phase: str
    phase_confidence: float
    is_phase_transition: bool = False

    # Validation
    is_valid: bool = True
    violations: List[str] = field(default_factory=list)

    # Corrections applied
    calibration_corrections: int = 0
    phase_corrections: int = 0

    # Joint scores (0-1, higher is better)
    joint_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class ThrowSummary:
    """Summary of a complete throw analysis."""
    total_frames: int
    phases_detected: List[str]
    phase_transitions: List[Dict]

    # Quality metrics
    avg_joint_score: float = 0.0
    avg_phase_confidence: float = 0.0
    total_violations: int = 0
    total_corrections: int = 0

    # Peak metrics
    peak_wrist_velocity: float = 0.0
    release_frame: Optional[int] = None

    # Phase durations
    phase_durations: Dict[str, float] = field(default_factory=dict)


class EliteTrainedPipeline:
    """Complete elite-trained pose processing pipeline."""

    def __init__(
        self,
        fps: float = 30.0,
        enable_calibration: bool = True,
        enable_phase_detection: bool = True,
        enable_phase_constraints: bool = True,
        correction_strength: float = 0.3,
    ):
        """Initialize the elite-trained pipeline.

        Args:
            fps: Video frame rate
            enable_calibration: Use calibration-based correction
            enable_phase_detection: Detect throw phases
            enable_phase_constraints: Apply phase-specific constraints
            correction_strength: How strongly to apply corrections (0-1)
        """
        self.fps = fps
        self.enable_calibration = enable_calibration
        self.enable_phase_detection = enable_phase_detection
        self.enable_phase_constraints = enable_phase_constraints

        # Initialize models
        self._init_models()

        # Create processors
        self.calibration_processor: Optional[CalibratedPostProcessor] = None
        self.phase_enforcer: Optional[PhaseAwareEnforcer] = None

        if self.enable_calibration and self.calibration:
            self.calibration_processor = CalibratedPostProcessor(
                profile=self.calibration,
                bone_length_tolerance=2.5,
                velocity_tolerance=1.5,
                correct_outliers=True,
            )

        if self.enable_phase_detection or self.enable_phase_constraints:
            self.phase_enforcer = PhaseAwareEnforcer(
                model=self.phase_model,
                fps=fps,
                correction_strength=correction_strength,
            )

        # State tracking
        self.frame_count = 0
        self._results_history: List[EliteProcessingResult] = []
        self._prev_phase: Optional[str] = None

        # Peak tracking
        self._peak_wrist_velocity = 0.0
        self._release_frame: Optional[int] = None

    def _init_models(self):
        """Initialize all elite models."""
        # Calibration profile
        self.calibration = get_calibration_profile()
        if self.calibration is None:
            try:
                self.calibration = init_calibration()
                logger.info("Loaded calibration profile")
            except Exception as e:
                logger.warning("Failed to load calibration: %s", e)
                self.calibration = None

        # Velocity model
        self.velocity_model = get_velocity_model()
        if self.velocity_model is None:
            try:
                self.velocity_model = init_velocity_model()
                logger.info("Loaded velocity model")
            except Exception as e:
                logger.warning("Failed to load velocity model: %s", e)
                self.velocity_model = None

        # Phase-specific model
        self.phase_model = get_phase_model()
        if self.phase_model is None:
            try:
                self.phase_model = init_phase_model()
                logger.info("Loaded phase-specific model")
            except Exception as e:
                logger.warning("Failed to load phase model: %s", e)
                self.phase_model = None

    def process_frame(
        self,
        landmarks: List[LandmarkTuple],
        frame_idx: Optional[int] = None,
    ) -> EliteProcessingResult:
        """Process a single frame through the elite-trained pipeline.

        Args:
            landmarks: 33 landmark tuples
            frame_idx: Optional frame index (uses internal counter if not provided)

        Returns:
            EliteProcessingResult with corrected landmarks and analysis
        """
        if frame_idx is None:
            frame_idx = self.frame_count

        corrected = list(landmarks)
        result = EliteProcessingResult(
            frame_idx=frame_idx,
            landmarks=corrected,
            phase="unknown",
            phase_confidence=0.5,
        )

        # Step 1: Calibration-based correction
        if self.calibration_processor:
            corrected = self.calibration_processor.process(corrected)
            result.calibration_corrections = self.calibration_processor.corrections_made

        # Step 2: Phase detection and constraint enforcement
        if self.phase_enforcer:
            corrected, phase_result = self.phase_enforcer.process_frame(corrected, frame_idx)

            result.phase = phase_result.phase
            result.phase_confidence = phase_result.phase_confidence
            result.is_valid = phase_result.is_valid
            result.violations = phase_result.violations
            result.phase_corrections = phase_result.corrections_applied
            result.joint_scores = phase_result.joint_scores

            # Check for phase transition
            if self._prev_phase and self._prev_phase != result.phase:
                result.is_phase_transition = True

                # Track release frame
                if result.phase == "release" and self._release_frame is None:
                    self._release_frame = frame_idx

            self._prev_phase = result.phase

        result.landmarks = corrected

        # Track peak velocity (from phase enforcer's velocity history)
        if self.phase_enforcer:
            wrist_history = (
                self.phase_enforcer._velocity_history.get("right_wrist") or
                self.phase_enforcer._velocity_history.get("left_wrist") or []
            )
            if wrist_history:
                current_vel = wrist_history[-1]
                if current_vel > self._peak_wrist_velocity:
                    self._peak_wrist_velocity = current_vel

        # Store result
        self._results_history.append(result)
        self.frame_count += 1

        return result

    def get_throw_summary(self) -> ThrowSummary:
        """Get summary of the processed throw."""
        if not self._results_history:
            return ThrowSummary(
                total_frames=0,
                phases_detected=[],
                phase_transitions=[],
            )

        # Collect phases and transitions
        phases_detected = []
        phase_transitions = []
        prev_phase = None

        phase_start_frames: Dict[str, int] = {}
        phase_durations: Dict[str, float] = {}

        for result in self._results_history:
            if result.phase != prev_phase:
                if prev_phase is not None:
                    phase_transitions.append({
                        "frame": result.frame_idx,
                        "from": prev_phase,
                        "to": result.phase,
                    })

                    # Calculate duration of previous phase
                    if prev_phase in phase_start_frames:
                        duration_frames = result.frame_idx - phase_start_frames[prev_phase]
                        duration_ms = duration_frames * (1000.0 / self.fps)
                        phase_durations[prev_phase] = duration_ms

                if result.phase not in phases_detected:
                    phases_detected.append(result.phase)

                phase_start_frames[result.phase] = result.frame_idx
                prev_phase = result.phase

        # Final phase duration
        if prev_phase and prev_phase in phase_start_frames:
            duration_frames = self.frame_count - phase_start_frames[prev_phase]
            duration_ms = duration_frames * (1000.0 / self.fps)
            phase_durations[prev_phase] = duration_ms

        # Compute averages
        avg_joint_score = 0.0
        avg_phase_confidence = 0.0
        total_violations = 0
        total_corrections = 0

        for result in self._results_history:
            if result.joint_scores:
                avg_joint_score += np.mean(list(result.joint_scores.values()))
            avg_phase_confidence += result.phase_confidence
            total_violations += len(result.violations)
            total_corrections += result.calibration_corrections + result.phase_corrections

        n_results = len(self._results_history)
        avg_joint_score /= n_results
        avg_phase_confidence /= n_results

        return ThrowSummary(
            total_frames=self.frame_count,
            phases_detected=phases_detected,
            phase_transitions=phase_transitions,
            avg_joint_score=float(avg_joint_score),
            avg_phase_confidence=float(avg_phase_confidence),
            total_violations=total_violations,
            total_corrections=total_corrections,
            peak_wrist_velocity=self._peak_wrist_velocity,
            release_frame=self._release_frame,
            phase_durations=phase_durations,
        )

    def reset(self):
        """Reset pipeline state."""
        self.frame_count = 0
        self._results_history.clear()
        self._prev_phase = None
        self._peak_wrist_velocity = 0.0
        self._release_frame = None

        if self.calibration_processor:
            self.calibration_processor.reset()
        if self.phase_enforcer:
            self.phase_enforcer.reset()


def process_throw_with_elite_pipeline(
    landmarks_sequence: List[List[LandmarkTuple]],
    fps: float = 30.0,
) -> Tuple[List[List[LandmarkTuple]], ThrowSummary]:
    """Process a complete throw sequence with the elite-trained pipeline.

    Args:
        landmarks_sequence: List of frames, each with 33 landmarks
        fps: Video frame rate

    Returns:
        (corrected_sequence, throw_summary)
    """
    pipeline = EliteTrainedPipeline(fps=fps)
    corrected_sequence = []

    for frame_idx, landmarks in enumerate(landmarks_sequence):
        result = pipeline.process_frame(landmarks, frame_idx)
        corrected_sequence.append(result.landmarks)

    summary = pipeline.get_throw_summary()
    return corrected_sequence, summary


def create_elite_pipeline(fps: float = 30.0) -> EliteTrainedPipeline:
    """Factory function to create configured elite pipeline."""
    return EliteTrainedPipeline(
        fps=fps,
        enable_calibration=True,
        enable_phase_detection=True,
        enable_phase_constraints=True,
        correction_strength=0.3,
    )


if __name__ == "__main__":
    import json

    logging.basicConfig(level=logging.INFO)

    poses_dir = Path("/Applications/throws_tracker/data/biomechanics/elite_database/poses")
    test_file = poses_dir / "standing-javelin-throw-50m-ytshorts.savetube.vip.json"

    print(f"Testing elite-trained pipeline with: {test_file.name}")

    with open(test_file, "r") as f:
        data = json.load(f)

    landmarks = data.get("landmarks", [])
    fps = data.get("fps", 30.0)

    print(f"  Frames: {len(landmarks)}, FPS: {fps}")

    # Process with elite pipeline
    corrected, summary = process_throw_with_elite_pipeline(landmarks, fps)

    print(f"\n{'='*60}")
    print(f"ELITE-TRAINED PIPELINE SUMMARY")
    print(f"{'='*60}")

    print(f"\nThrow Analysis:")
    print(f"  Total frames: {summary.total_frames}")
    print(f"  Phases detected: {summary.phases_detected}")
    print(f"  Phase transitions: {len(summary.phase_transitions)}")
    print(f"  Release frame: {summary.release_frame}")

    print(f"\nQuality Metrics:")
    print(f"  Average joint score: {summary.avg_joint_score:.2%}")
    print(f"  Average phase confidence: {summary.avg_phase_confidence:.2%}")
    print(f"  Peak wrist velocity: {summary.peak_wrist_velocity:.3f}")

    print(f"\nCorrections & Violations:")
    print(f"  Total violations: {summary.total_violations}")
    print(f"  Total corrections: {summary.total_corrections}")

    print(f"\nPhase Durations:")
    for phase, duration in summary.phase_durations.items():
        print(f"  {phase}: {duration:.1f}ms")

    print(f"\nPhase Transitions:")
    for trans in summary.phase_transitions:
        print(f"  Frame {trans['frame']}: {trans['from']} -> {trans['to']}")
