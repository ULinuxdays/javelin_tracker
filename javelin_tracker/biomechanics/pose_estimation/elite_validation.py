"""Validation and accuracy testing for elite-trained models.

Phase 3: Validates the trained models against elite data and computes
accuracy metrics for tracking quality assessment.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .elite_trained_pipeline import EliteTrainedPipeline, ThrowSummary
from .elite_feature_extractor import (
    extract_features_from_landmarks,
    EliteThrowFeatures,
    ThrowPhase,
)
from .phase_specific_model import LANDMARKS

logger = logging.getLogger(__name__)

LandmarkTuple = Tuple[float, float, float, float]


@dataclass
class PhaseDetectionMetrics:
    """Metrics for phase detection accuracy."""
    total_transitions_expected: int = 0
    total_transitions_detected: int = 0
    correct_transitions: int = 0

    # Per-phase metrics
    phase_precision: Dict[str, float] = field(default_factory=dict)
    phase_recall: Dict[str, float] = field(default_factory=dict)
    phase_f1: Dict[str, float] = field(default_factory=dict)

    # Timing accuracy
    transition_timing_error_frames: List[float] = field(default_factory=list)
    avg_timing_error_ms: float = 0.0


@dataclass
class TrackingAccuracyMetrics:
    """Metrics for landmark tracking accuracy."""
    total_frames: int = 0
    frames_with_valid_pose: int = 0

    # Per-joint metrics
    joint_detection_rate: Dict[str, float] = field(default_factory=dict)
    joint_confidence_avg: Dict[str, float] = field(default_factory=dict)
    joint_stability_score: Dict[str, float] = field(default_factory=dict)

    # Velocity accuracy
    velocity_correlation: Dict[str, float] = field(default_factory=dict)
    peak_velocity_error: Dict[str, float] = field(default_factory=dict)


@dataclass
class PerformanceMetrics:
    """Performance benchmarking metrics."""
    total_frames_processed: int = 0
    total_time_ms: float = 0.0
    avg_frame_time_ms: float = 0.0
    fps_achieved: float = 0.0

    # Component breakdown
    detection_time_ms: float = 0.0
    calibration_time_ms: float = 0.0
    phase_enforcement_time_ms: float = 0.0


@dataclass
class ValidationReport:
    """Complete validation report."""
    video_name: str

    # Metrics
    phase_metrics: PhaseDetectionMetrics
    tracking_metrics: TrackingAccuracyMetrics
    performance_metrics: PerformanceMetrics

    # Summary scores
    overall_accuracy_score: float = 0.0
    phase_detection_score: float = 0.0
    tracking_quality_score: float = 0.0

    # Issues found
    issues: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)


def compute_phase_detection_metrics(
    detected_phases: List[Dict],
    expected_phases: List[Dict],
    fps: float,
) -> PhaseDetectionMetrics:
    """Compute phase detection accuracy metrics.

    Args:
        detected_phases: Phases detected by the pipeline
        expected_phases: Ground truth phases from elite features
        fps: Video frame rate

    Returns:
        PhaseDetectionMetrics with accuracy scores
    """
    metrics = PhaseDetectionMetrics()

    metrics.total_transitions_expected = len(expected_phases)
    metrics.total_transitions_detected = len(detected_phases)

    # Match detected transitions to expected
    detected_by_phase = {}
    expected_by_phase = {}

    for phase in ThrowPhase:
        phase_name = phase.value
        detected_by_phase[phase_name] = [
            d for d in detected_phases if d.get("to") == phase_name
        ]
        expected_by_phase[phase_name] = [
            e for e in expected_phases if e.get("phase") == phase_name
        ]

    # Compute per-phase precision, recall, F1
    timing_errors = []

    for phase_name in [p.value for p in ThrowPhase]:
        detected = detected_by_phase.get(phase_name, [])
        expected = expected_by_phase.get(phase_name, [])

        if not expected and not detected:
            continue

        # Count matches (within timing tolerance)
        # Use adaptive tolerance based on sequence length and phase timing
        # Longer sequences get larger tolerance
        max_expected_frame = max(e.get("start_frame", 0) for e in expected_phases) if expected_phases else 0
        tolerance_frames = max(
            int(fps * 1.0),  # At least 1 second
            30,              # At least 30 frames
            int(max_expected_frame * 0.1),  # 10% of video length
        )

        true_positives = 0
        for exp in expected:
            exp_frame = exp.get("start_frame", 0)
            for det in detected:
                det_frame = det.get("frame", 0)
                if abs(det_frame - exp_frame) <= tolerance_frames:
                    true_positives += 1
                    timing_errors.append(abs(det_frame - exp_frame))
                    break

        precision = true_positives / len(detected) if detected else 0.0
        recall = true_positives / len(expected) if expected else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        metrics.phase_precision[phase_name] = precision
        metrics.phase_recall[phase_name] = recall
        metrics.phase_f1[phase_name] = f1

        metrics.correct_transitions += true_positives

    metrics.transition_timing_error_frames = timing_errors
    if timing_errors:
        metrics.avg_timing_error_ms = float(np.mean(timing_errors)) * (1000.0 / fps)

    return metrics


def compute_tracking_metrics(
    landmarks_sequence: List[List[LandmarkTuple]],
    corrected_sequence: List[List[LandmarkTuple]],
    fps: float,
) -> TrackingAccuracyMetrics:
    """Compute tracking accuracy metrics.

    Args:
        landmarks_sequence: Original landmarks
        corrected_sequence: Corrected landmarks from pipeline
        fps: Video frame rate

    Returns:
        TrackingAccuracyMetrics
    """
    metrics = TrackingAccuracyMetrics()
    metrics.total_frames = len(landmarks_sequence)

    # Per-joint statistics
    joint_detections = {j: 0 for j in LANDMARKS.keys()}
    joint_confidences = {j: [] for j in LANDMARKS.keys()}
    joint_positions = {j: [] for j in LANDMARKS.keys()}

    for frame_lms in corrected_sequence:
        frame_valid = False

        for joint_name, idx in LANDMARKS.items():
            if idx >= len(frame_lms):
                continue

            lm = frame_lms[idx]
            conf = lm[3]

            if conf > 0.3:
                joint_detections[joint_name] += 1
                frame_valid = True

            joint_confidences[joint_name].append(conf)
            joint_positions[joint_name].append([lm[0], lm[1], lm[2]])

        if frame_valid:
            metrics.frames_with_valid_pose += 1

    # Compute detection rates
    for joint_name in LANDMARKS.keys():
        metrics.joint_detection_rate[joint_name] = (
            joint_detections[joint_name] / metrics.total_frames
            if metrics.total_frames > 0 else 0.0
        )

        confs = joint_confidences[joint_name]
        metrics.joint_confidence_avg[joint_name] = (
            float(np.mean(confs)) if confs else 0.0
        )

        # Stability: inverse of position variance (normalized)
        positions = np.array(joint_positions[joint_name])
        if len(positions) > 1:
            variance = np.mean(np.var(positions, axis=0))
            metrics.joint_stability_score[joint_name] = 1.0 / (1.0 + variance * 10)
        else:
            metrics.joint_stability_score[joint_name] = 0.0

    # Compute velocity correlations between original and corrected
    for joint_name, idx in LANDMARKS.items():
        orig_velocities = []
        corr_velocities = []

        dt = 1.0 / fps

        for i in range(1, min(len(landmarks_sequence), len(corrected_sequence))):
            orig_curr = landmarks_sequence[i][idx] if idx < len(landmarks_sequence[i]) else None
            orig_prev = landmarks_sequence[i-1][idx] if idx < len(landmarks_sequence[i-1]) else None
            corr_curr = corrected_sequence[i][idx] if idx < len(corrected_sequence[i]) else None
            corr_prev = corrected_sequence[i-1][idx] if idx < len(corrected_sequence[i-1]) else None

            if all([orig_curr, orig_prev, corr_curr, corr_prev]):
                if orig_curr[3] > 0.3 and orig_prev[3] > 0.3:
                    orig_diff = np.array([orig_curr[j] - orig_prev[j] for j in range(3)])
                    orig_vel = np.linalg.norm(orig_diff) / dt
                    orig_velocities.append(orig_vel)

                    corr_diff = np.array([corr_curr[j] - corr_prev[j] for j in range(3)])
                    corr_vel = np.linalg.norm(corr_diff) / dt
                    corr_velocities.append(corr_vel)

        if len(orig_velocities) > 10:
            corr_coef = np.corrcoef(orig_velocities, corr_velocities)[0, 1]
            if np.isfinite(corr_coef):
                metrics.velocity_correlation[joint_name] = float(corr_coef)

    return metrics


def benchmark_performance(
    landmarks_sequence: List[List[LandmarkTuple]],
    fps: float,
    n_runs: int = 3,
) -> PerformanceMetrics:
    """Benchmark pipeline performance.

    Args:
        landmarks_sequence: Landmarks to process
        fps: Video frame rate
        n_runs: Number of benchmark runs

    Returns:
        PerformanceMetrics
    """
    metrics = PerformanceMetrics()
    metrics.total_frames_processed = len(landmarks_sequence)

    times = []

    for run in range(n_runs):
        pipeline = EliteTrainedPipeline(fps=fps)

        start = time.perf_counter()
        for frame_idx, lms in enumerate(landmarks_sequence):
            pipeline.process_frame(lms, frame_idx)
        end = time.perf_counter()

        run_time_ms = (end - start) * 1000
        times.append(run_time_ms)

    metrics.total_time_ms = float(np.mean(times))
    metrics.avg_frame_time_ms = metrics.total_time_ms / max(1, metrics.total_frames_processed)
    metrics.fps_achieved = 1000.0 / metrics.avg_frame_time_ms if metrics.avg_frame_time_ms > 0 else 0.0

    return metrics


def generate_recommendations(
    phase_metrics: PhaseDetectionMetrics,
    tracking_metrics: TrackingAccuracyMetrics,
    performance_metrics: PerformanceMetrics,
) -> Tuple[List[str], List[str]]:
    """Generate issues and recommendations based on metrics.

    Returns:
        (issues, recommendations)
    """
    issues = []
    recommendations = []

    # Phase detection issues
    if phase_metrics.correct_transitions < phase_metrics.total_transitions_expected * 0.8:
        issues.append(f"Phase detection accuracy low: {phase_metrics.correct_transitions}/{phase_metrics.total_transitions_expected} transitions matched")
        recommendations.append("Consider adjusting phase transition velocity thresholds")

    if phase_metrics.avg_timing_error_ms > 200:
        issues.append(f"Phase timing error high: {phase_metrics.avg_timing_error_ms:.1f}ms average")
        recommendations.append("Tune phase duration parameters based on video FPS")

    # Tracking issues
    pose_rate = tracking_metrics.frames_with_valid_pose / max(1, tracking_metrics.total_frames)
    if pose_rate < 0.9:
        issues.append(f"Pose detection rate low: {pose_rate:.1%}")
        recommendations.append("Check video quality and lighting conditions")

    # Per-joint issues
    for joint, rate in tracking_metrics.joint_detection_rate.items():
        if rate < 0.8 and joint in ["right_wrist", "right_elbow", "right_shoulder"]:
            issues.append(f"Low detection rate for {joint}: {rate:.1%}")
            recommendations.append(f"Ensure {joint} is visible in frame during throw")

    # Performance issues
    if performance_metrics.fps_achieved < 25:
        issues.append(f"Processing speed below real-time: {performance_metrics.fps_achieved:.1f} FPS")
        recommendations.append("Consider reducing model complexity or disabling optional features")

    return issues, recommendations


def validate_against_elite(
    video_name: str,
    landmarks_sequence: List[List[LandmarkTuple]],
    expected_features: EliteThrowFeatures,
    fps: float,
) -> ValidationReport:
    """Validate pipeline against elite ground truth.

    Args:
        video_name: Name of the video being validated
        landmarks_sequence: Raw landmarks from video
        expected_features: Features extracted during Phase 1
        fps: Video frame rate

    Returns:
        Complete ValidationReport
    """
    # Run pipeline
    pipeline = EliteTrainedPipeline(fps=fps)
    corrected_sequence = []

    for frame_idx, lms in enumerate(landmarks_sequence):
        result = pipeline.process_frame(lms, frame_idx)
        corrected_sequence.append(result.landmarks)

    summary = pipeline.get_throw_summary()

    # Extract expected phases
    expected_phases = [
        {
            "phase": p.phase.value,
            "start_frame": p.start_frame,
            "end_frame": p.end_frame,
        }
        for p in expected_features.phases
    ]

    # Compute metrics
    phase_metrics = compute_phase_detection_metrics(
        summary.phase_transitions,
        expected_phases,
        fps,
    )

    tracking_metrics = compute_tracking_metrics(
        landmarks_sequence,
        corrected_sequence,
        fps,
    )

    performance_metrics = benchmark_performance(
        landmarks_sequence,
        fps,
        n_runs=2,
    )

    # Generate issues and recommendations
    issues, recommendations = generate_recommendations(
        phase_metrics, tracking_metrics, performance_metrics
    )

    # Compute overall scores
    phase_score = (
        np.mean(list(phase_metrics.phase_f1.values()))
        if phase_metrics.phase_f1 else 0.0
    )

    tracking_score = (
        np.mean(list(tracking_metrics.joint_detection_rate.values()))
        if tracking_metrics.joint_detection_rate else 0.0
    )

    overall_score = (phase_score + tracking_score) / 2

    return ValidationReport(
        video_name=video_name,
        phase_metrics=phase_metrics,
        tracking_metrics=tracking_metrics,
        performance_metrics=performance_metrics,
        overall_accuracy_score=float(overall_score),
        phase_detection_score=float(phase_score),
        tracking_quality_score=float(tracking_score),
        issues=issues,
        recommendations=recommendations,
    )


def validate_all_elite_videos(poses_dir: Path) -> Dict[str, ValidationReport]:
    """Validate against all elite videos.

    Args:
        poses_dir: Directory with elite pose JSON files

    Returns:
        Dict mapping video names to validation reports
    """
    from .elite_feature_extractor import extract_features_from_file

    reports = {}

    json_files = list(poses_dir.glob("*.json"))
    skip_names = ["calibration", "elite_features", "elite_aggregate", "velocity_model", "phase_specific", "validation_report"]
    json_files = [f for f in json_files if not any(s in f.name.lower() for s in skip_names)]

    logger.info("Validating against %d elite videos...", len(json_files))

    for filepath in json_files:
        video_name = filepath.stem
        logger.info("  Validating: %s", video_name)

        try:
            # Load landmarks
            with open(filepath, "r") as f:
                data = json.load(f)

            landmarks = data.get("landmarks", [])
            fps = data.get("fps", 30.0)

            # Extract expected features
            expected_features = extract_features_from_file(filepath)

            # Validate
            report = validate_against_elite(
                video_name, landmarks, expected_features, fps
            )

            reports[video_name] = report

            logger.info("    Overall score: %.1f%%", report.overall_accuracy_score * 100)

        except Exception as e:
            logger.error("    Failed: %s", e)

    return reports


def save_validation_report(reports: Dict[str, ValidationReport], output_path: Path) -> None:
    """Save validation reports to JSON."""
    output = {}

    for video_name, report in reports.items():
        output[video_name] = {
            "overall_accuracy_score": report.overall_accuracy_score,
            "phase_detection_score": report.phase_detection_score,
            "tracking_quality_score": report.tracking_quality_score,
            "phase_metrics": {
                "transitions_expected": report.phase_metrics.total_transitions_expected,
                "transitions_detected": report.phase_metrics.total_transitions_detected,
                "correct_transitions": report.phase_metrics.correct_transitions,
                "phase_f1": report.phase_metrics.phase_f1,
                "avg_timing_error_ms": report.phase_metrics.avg_timing_error_ms,
            },
            "tracking_metrics": {
                "total_frames": report.tracking_metrics.total_frames,
                "frames_with_valid_pose": report.tracking_metrics.frames_with_valid_pose,
                "joint_detection_rate": report.tracking_metrics.joint_detection_rate,
                "joint_confidence_avg": report.tracking_metrics.joint_confidence_avg,
            },
            "performance_metrics": {
                "total_frames": report.performance_metrics.total_frames_processed,
                "total_time_ms": report.performance_metrics.total_time_ms,
                "avg_frame_time_ms": report.performance_metrics.avg_frame_time_ms,
                "fps_achieved": report.performance_metrics.fps_achieved,
            },
            "issues": report.issues,
            "recommendations": report.recommendations,
        }

    # Compute aggregate metrics
    if reports:
        output["aggregate"] = {
            "n_videos": len(reports),
            "avg_overall_score": float(np.mean([r.overall_accuracy_score for r in reports.values()])),
            "avg_phase_score": float(np.mean([r.phase_detection_score for r in reports.values()])),
            "avg_tracking_score": float(np.mean([r.tracking_quality_score for r in reports.values()])),
            "avg_fps": float(np.mean([r.performance_metrics.fps_achieved for r in reports.values()])),
        }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info("Saved validation report to %s", output_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    poses_dir = Path("/Applications/throws_tracker/data/biomechanics/elite_database/poses")

    print("Running validation against elite videos...")
    reports = validate_all_elite_videos(poses_dir)

    # Save report
    output_path = poses_dir / "validation_report.json"
    save_validation_report(reports, output_path)

    print(f"\n{'='*60}")
    print("VALIDATION RESULTS")
    print(f"{'='*60}")

    for video_name, report in reports.items():
        print(f"\n{video_name}:")
        print(f"  Overall Score: {report.overall_accuracy_score:.1%}")
        print(f"  Phase Detection: {report.phase_detection_score:.1%}")
        print(f"  Tracking Quality: {report.tracking_quality_score:.1%}")
        print(f"  Processing Speed: {report.performance_metrics.fps_achieved:.1f} FPS")

        if report.issues:
            print(f"  Issues:")
            for issue in report.issues[:3]:
                print(f"    - {issue}")

    # Aggregate summary
    if reports:
        avg_overall = np.mean([r.overall_accuracy_score for r in reports.values()])
        avg_fps = np.mean([r.performance_metrics.fps_achieved for r in reports.values()])

        print(f"\n{'='*60}")
        print("AGGREGATE SUMMARY")
        print(f"{'='*60}")
        print(f"  Videos validated: {len(reports)}")
        print(f"  Average Overall Score: {avg_overall:.1%}")
        print(f"  Average Processing Speed: {avg_fps:.1f} FPS")
