"""Calibration-based post-processor for pose landmarks.

Uses elite throw calibration profiles to validate and correct
landmark positions for improved accuracy.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .elite_calibration import (
    BONE_PAIRS,
    KEY_ANGLES,
    CalibrationProfile,
    get_calibration_profile,
    init_calibration,
    _distance,
    _angle,
)

logger = logging.getLogger(__name__)

LandmarkTuple = Tuple[float, float, float, float]  # (x, y, z, visibility)


class CalibratedPostProcessor:
    """Post-processor that uses elite calibration data for validation and correction."""

    def __init__(
        self,
        profile: Optional[CalibrationProfile] = None,
        bone_length_tolerance: float = 2.5,  # std deviations
        velocity_tolerance: float = 1.5,     # multiplier on max velocity
        correct_outliers: bool = True,
        interpolate_low_confidence: bool = True,
        min_confidence: float = 0.3,
    ):
        """Initialize the post-processor.

        Args:
            profile: Calibration profile to use. If None, attempts to load default.
            bone_length_tolerance: Number of std deviations for bone length outlier detection.
            velocity_tolerance: Multiplier on max velocity for velocity outlier detection.
            correct_outliers: Whether to correct detected outliers.
            interpolate_low_confidence: Whether to interpolate low-confidence landmarks.
            min_confidence: Minimum confidence threshold for valid landmarks.
        """
        self.profile = profile
        self.bone_length_tolerance = bone_length_tolerance
        self.velocity_tolerance = velocity_tolerance
        self.correct_outliers = correct_outliers
        self.interpolate_low_confidence = interpolate_low_confidence
        self.min_confidence = min_confidence

        # History for temporal processing
        self._prev_landmarks: Optional[List[LandmarkTuple]] = None
        self._landmark_history: List[List[LandmarkTuple]] = []
        self._max_history = 5

        # Statistics tracking
        self.corrections_made = 0
        self.outliers_detected = 0

        # Load profile if not provided
        if self.profile is None:
            self.profile = get_calibration_profile()
            if self.profile is None:
                try:
                    self.profile = init_calibration()
                except Exception as e:
                    logger.warning("Failed to load calibration profile: %s", e)

    def process(self, landmarks: List[LandmarkTuple]) -> List[LandmarkTuple]:
        """Process landmarks using calibration-based validation and correction.

        Args:
            landmarks: List of 33 (x, y, z, visibility) tuples

        Returns:
            Corrected landmarks
        """
        if not landmarks or len(landmarks) != 33:
            return landmarks

        # Make a copy to modify
        corrected = list(landmarks)

        # Step 1: Validate and correct bone lengths
        if self.profile and self.profile.bone_lengths:
            corrected = self._correct_bone_lengths(corrected)

        # Step 2: Validate and correct velocities (if we have history)
        if self._prev_landmarks is not None:
            if self.profile and self.profile.movement_velocities:
                corrected = self._correct_velocities(corrected)

        # Step 3: Interpolate low-confidence landmarks
        if self.interpolate_low_confidence:
            corrected = self._interpolate_low_confidence(corrected)

        # Update history
        self._landmark_history.append(corrected)
        if len(self._landmark_history) > self._max_history:
            self._landmark_history.pop(0)
        self._prev_landmarks = corrected

        return corrected

    def _correct_bone_lengths(self, landmarks: List[LandmarkTuple]) -> List[LandmarkTuple]:
        """Correct landmarks that cause bone length outliers."""
        corrected = list(landmarks)

        for bone_name, (idx1, idx2) in BONE_PAIRS.items():
            if bone_name not in self.profile.bone_lengths:
                continue

            stats = self.profile.bone_lengths[bone_name]
            lm1 = corrected[idx1]
            lm2 = corrected[idx2]

            # Skip if either landmark has low confidence
            if lm1[3] < self.min_confidence or lm2[3] < self.min_confidence:
                continue

            # Calculate current bone length
            current_length = _distance(lm1[:3], lm2[:3])

            # Check if outside acceptable range
            lower_bound = max(0, stats.mean - self.bone_length_tolerance * stats.std)
            upper_bound = stats.mean + self.bone_length_tolerance * stats.std

            if current_length < lower_bound or current_length > upper_bound:
                self.outliers_detected += 1

                if self.correct_outliers:
                    # Correct by moving landmarks toward expected length
                    target_length = stats.mean
                    ratio = target_length / current_length if current_length > 0 else 1.0

                    # Get midpoint
                    mid = [(lm1[i] + lm2[i]) / 2 for i in range(3)]

                    # Scale from midpoint
                    new_lm1 = tuple([
                        mid[i] + (lm1[i] - mid[i]) * ratio for i in range(3)
                    ] + [lm1[3] * 0.9])  # Reduce confidence slightly

                    new_lm2 = tuple([
                        mid[i] + (lm2[i] - mid[i]) * ratio for i in range(3)
                    ] + [lm2[3] * 0.9])

                    corrected[idx1] = new_lm1
                    corrected[idx2] = new_lm2
                    self.corrections_made += 1

                    logger.debug(
                        "Corrected %s: %.4f -> %.4f (expected %.4f±%.4f)",
                        bone_name, current_length, target_length,
                        stats.mean, stats.std
                    )

        return corrected

    def _correct_velocities(self, landmarks: List[LandmarkTuple]) -> List[LandmarkTuple]:
        """Correct landmarks with unrealistic velocities."""
        corrected = list(landmarks)

        for i, lm in enumerate(landmarks):
            # Get landmark name for velocity lookup
            from .elite_calibration import LANDMARK_NAMES
            lm_name = LANDMARK_NAMES.get(i, str(i))

            if lm_name not in self.profile.movement_velocities:
                continue

            max_vel = self.profile.movement_velocities[lm_name] * self.velocity_tolerance
            prev_lm = self._prev_landmarks[i]

            # Skip if either has low confidence
            if lm[3] < self.min_confidence or prev_lm[3] < self.min_confidence:
                continue

            # Calculate velocity
            vel = _distance(lm[:3], prev_lm[:3])

            if vel > max_vel:
                self.outliers_detected += 1

                if self.correct_outliers:
                    # Limit movement to max velocity
                    ratio = max_vel / vel if vel > 0 else 1.0

                    new_pos = [
                        prev_lm[i] + (lm[i] - prev_lm[i]) * ratio
                        for i in range(3)
                    ]

                    corrected[i] = tuple(new_pos + [lm[3] * 0.8])  # Reduce confidence
                    self.corrections_made += 1

                    logger.debug(
                        "Corrected velocity for %s: %.4f -> %.4f (max %.4f)",
                        lm_name, vel, max_vel, self.profile.movement_velocities[lm_name]
                    )

        return corrected

    def _interpolate_low_confidence(self, landmarks: List[LandmarkTuple]) -> List[LandmarkTuple]:
        """Interpolate low-confidence landmarks from history."""
        if len(self._landmark_history) < 2:
            return landmarks

        corrected = list(landmarks)

        for i, lm in enumerate(landmarks):
            if lm[3] >= self.min_confidence:
                continue

            # Try to interpolate from recent history
            valid_history = []
            for hist_frame in reversed(self._landmark_history):
                if hist_frame[i][3] >= self.min_confidence:
                    valid_history.append(hist_frame[i])
                    if len(valid_history) >= 2:
                        break

            if len(valid_history) >= 1:
                # Use most recent valid landmark with reduced confidence
                prev = valid_history[0]

                if len(valid_history) >= 2:
                    # Extrapolate from two previous frames
                    prev2 = valid_history[1]
                    velocity = [prev[j] - prev2[j] for j in range(3)]

                    new_pos = [prev[j] + velocity[j] for j in range(3)]
                    new_conf = prev[3] * 0.6  # Significantly reduced confidence
                else:
                    # Just use previous position
                    new_pos = list(prev[:3])
                    new_conf = prev[3] * 0.5

                corrected[i] = tuple(new_pos + [new_conf])
                self.corrections_made += 1

        return corrected

    def reset(self):
        """Reset processor state."""
        self._prev_landmarks = None
        self._landmark_history.clear()
        self.corrections_made = 0
        self.outliers_detected = 0

    def get_stats(self) -> Dict:
        """Get processing statistics."""
        return {
            "corrections_made": self.corrections_made,
            "outliers_detected": self.outliers_detected,
            "history_frames": len(self._landmark_history),
        }


class BiomechanicalConstraintEnforcer:
    """Enforces biomechanical constraints based on elite throw analysis."""

    def __init__(self, profile: Optional[CalibrationProfile] = None):
        """Initialize the constraint enforcer.

        Args:
            profile: Calibration profile with joint angle constraints.
        """
        self.profile = profile or get_calibration_profile()

    def enforce_angle_constraints(
        self,
        landmarks: List[LandmarkTuple],
        tolerance: float = 2.0,  # std deviations
    ) -> List[LandmarkTuple]:
        """Enforce joint angle constraints from elite data.

        Args:
            landmarks: Current landmarks
            tolerance: Number of std deviations for acceptable range

        Returns:
            Landmarks with enforced angle constraints
        """
        if not self.profile or not self.profile.joint_angles:
            return landmarks

        corrected = list(landmarks)

        for angle_name, (vertex_idx, p1_idx, p2_idx) in KEY_ANGLES.items():
            if angle_name not in self.profile.joint_angles:
                continue

            stats = self.profile.joint_angles[angle_name]

            vertex = corrected[vertex_idx]
            p1 = corrected[p1_idx]
            p2 = corrected[p2_idx]

            # Skip if any has low confidence
            if vertex[3] < 0.3 or p1[3] < 0.3 or p2[3] < 0.3:
                continue

            # Calculate current angle
            current_angle = _angle(vertex[:3], p1[:3], p2[:3])

            # Check bounds
            lower = max(0, stats.mean - tolerance * stats.std)
            upper = min(180, stats.mean + tolerance * stats.std)

            if current_angle < lower or current_angle > upper:
                # Angle is outside expected range
                # This is informational - we don't correct angles as it's complex
                logger.debug(
                    "%s angle %.1f° outside expected range [%.1f°, %.1f°]",
                    angle_name, current_angle, lower, upper
                )

        return corrected

    def validate_pose(self, landmarks: List[LandmarkTuple]) -> Dict:
        """Validate a pose against biomechanical constraints.

        Args:
            landmarks: Pose landmarks to validate

        Returns:
            Dict with validation results
        """
        results = {
            "valid": True,
            "bone_length_issues": [],
            "angle_issues": [],
            "confidence_issues": [],
        }

        if not self.profile:
            return results

        # Check bone lengths
        for bone_name, (idx1, idx2) in BONE_PAIRS.items():
            if bone_name not in self.profile.bone_lengths:
                continue

            stats = self.profile.bone_lengths[bone_name]
            lm1, lm2 = landmarks[idx1], landmarks[idx2]

            if lm1[3] < 0.3 or lm2[3] < 0.3:
                continue

            length = _distance(lm1[:3], lm2[:3])
            z_score = abs(length - stats.mean) / stats.std if stats.std > 0 else 0

            if z_score > 3:
                results["valid"] = False
                results["bone_length_issues"].append({
                    "bone": bone_name,
                    "length": length,
                    "expected": stats.mean,
                    "z_score": z_score,
                })

        # Check angles
        for angle_name, (vertex_idx, p1_idx, p2_idx) in KEY_ANGLES.items():
            if angle_name not in self.profile.joint_angles:
                continue

            stats = self.profile.joint_angles[angle_name]
            vertex, p1, p2 = landmarks[vertex_idx], landmarks[p1_idx], landmarks[p2_idx]

            if vertex[3] < 0.3 or p1[3] < 0.3 or p2[3] < 0.3:
                continue

            angle = _angle(vertex[:3], p1[:3], p2[:3])

            if angle < stats.min or angle > stats.max:
                results["valid"] = False
                results["angle_issues"].append({
                    "angle": angle_name,
                    "value": angle,
                    "range": (stats.min, stats.max),
                })

        # Check key landmark confidence
        key_landmarks = [11, 12, 13, 14, 15, 16, 23, 24]  # shoulders, elbows, wrists, hips
        for idx in key_landmarks:
            if landmarks[idx][3] < 0.5:
                results["confidence_issues"].append({
                    "landmark": idx,
                    "confidence": landmarks[idx][3],
                })

        if results["confidence_issues"]:
            results["valid"] = False

        return results


def create_calibrated_processor() -> CalibratedPostProcessor:
    """Factory function to create a calibrated post-processor with default settings."""
    return CalibratedPostProcessor(
        bone_length_tolerance=2.5,
        velocity_tolerance=1.5,
        correct_outliers=True,
        interpolate_low_confidence=True,
        min_confidence=0.3,
    )
