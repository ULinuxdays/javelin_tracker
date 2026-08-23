import importlib
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("mediapipe")


def _reload_config_with_env(monkeypatch, **env_vars):
    import javelin_tracker.biomechanics.config as config

    for key, value in env_vars.items():
        monkeypatch.setenv(key, str(value))
    reloaded = importlib.reload(config)
    return reloaded


def test_config_env_overrides(monkeypatch):
    # Override confidence threshold and smoothing window via env, then reload.
    config = _reload_config_with_env(
        monkeypatch,
        JAVELIN_CONFIDENCE_THRESHOLD="0.9",
        JAVELIN_FRAME_SMOOTHING_WINDOW="7",
    )
    assert config.CONFIDENCE_THRESHOLD == 0.9
    assert config.FRAME_SMOOTHING_WINDOW == 7
    # Ensure MediaPipe indices validation runs without warning on default enum.
    config.validate_mediapipe_indices()

    # Clean up by reloading with env cleared.
    monkeypatch.delenv("JAVELIN_CONFIDENCE_THRESHOLD", raising=False)
    monkeypatch.delenv("JAVELIN_FRAME_SMOOTHING_WINDOW", raising=False)
    importlib.reload(config)


def test_key_joints_match_mediapipe_enums():
    import mediapipe as mp
    from javelin_tracker.biomechanics.config import JAVELIN_KEY_JOINTS

    if not hasattr(mp, "solutions") or not getattr(mp, "solutions", None) or not hasattr(mp.solutions, "holistic"):
        pytest.skip("MediaPipe solutions API is unavailable in this environment.")

    pose_enum = mp.solutions.holistic.PoseLandmark
    assert JAVELIN_KEY_JOINTS["shoulders"] == (
        pose_enum.LEFT_SHOULDER.value,
        pose_enum.RIGHT_SHOULDER.value,
    )
    assert JAVELIN_KEY_JOINTS["elbows"] == (
        pose_enum.LEFT_ELBOW.value,
        pose_enum.RIGHT_ELBOW.value,
    )
    assert JAVELIN_KEY_JOINTS["wrists"] == (
        pose_enum.LEFT_WRIST.value,
        pose_enum.RIGHT_WRIST.value,
    )
    assert JAVELIN_KEY_JOINTS["hips"] == (
        pose_enum.LEFT_HIP.value,
        pose_enum.RIGHT_HIP.value,
    )
    assert JAVELIN_KEY_JOINTS["knees"] == (
        pose_enum.LEFT_KNEE.value,
        pose_enum.RIGHT_KNEE.value,
    )


def test_pose_detector_process_frame():
    from javelin_tracker.biomechanics.pose_estimation import PoseDetector

    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    with PoseDetector() as detector:
        result1 = detector.process_frame(dummy_frame)
        result2 = detector.process_frame(dummy_frame)

    assert result1["frame_idx"] == 0
    assert result2["frame_idx"] == 1
    assert len(result1["landmarks"]) == 33
    assert all(len(lm) == 4 for lm in result1["landmarks"])
    assert set(result1["hands_data"].keys()) == {"left", "right"}
    assert isinstance(result1["pose_confidence_avg"], float)


def _make_temp_video(tmp_path: Path, num_frames: int = 5) -> Path:
    path = tmp_path / "sample.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    fps = 30
    writer = cv2.VideoWriter(str(path), fourcc, fps, (64, 64))
    for _ in range(num_frames):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_video_metadata_and_extraction(tmp_path):
    from javelin_tracker.biomechanics.utils import extract_frames, get_video_metadata, validate_video_readable

    video_path = _make_temp_video(tmp_path)

    validation = validate_video_readable(video_path)
    assert validation["readable"] is True
    assert validation["width"] == 64
    assert validation["height"] == 64

    metadata = get_video_metadata(video_path)
    assert metadata["width"] == 64
    assert metadata["height"] == 64
    assert metadata["total_frames"] >= 5

    frames = list(extract_frames(video_path, fps=30))
    assert len(frames) == 5
    assert frames[0][0] == 0
    assert isinstance(frames[0][1], float)
    assert frames[0][2].shape == (64, 64, 3)

    frames_rgb_resized = list(extract_frames(video_path, output_format="RGB", resize_to=(32, 32)))
    assert frames_rgb_resized[0][2].shape == (32, 32, 3)


def test_validate_video_readable_errors_on_corrupted(tmp_path):
    from javelin_tracker.biomechanics.utils import validate_video_readable

    corrupted = tmp_path / "corrupted.avi"
    corrupted.write_text("not a video file", encoding="utf-8")

    with pytest.raises((ValueError, RuntimeError)):
        validate_video_readable(corrupted)


def test_smooth_landmarks_and_trajectory():
    from javelin_tracker.biomechanics.utils import smooth_landmarks, smooth_trajectory

    n_frames = 4
    # Create a simple ramp for landmarks (n_frames, 33, 3)
    base = np.linspace(0, 1, n_frames)[:, None, None]
    landmarks = np.repeat(base, 33, axis=1)
    landmarks = np.repeat(landmarks, 3, axis=2)

    smoothed = smooth_landmarks(landmarks, window_length=5, polyorder=2)
    assert smoothed.shape == landmarks.shape

    # Confidence weighting should preserve low-confidence frames.
    confidence = np.zeros((n_frames, 33))
    smoothed_conf = smooth_landmarks(landmarks, window_length=5, polyorder=2, confidence=confidence)
    assert np.allclose(smoothed_conf, landmarks)

    # Trajectory smoothing shape check.
    traj = np.stack([np.arange(n_frames), np.arange(n_frames)], axis=1).astype(float)
    traj_smoothed = smooth_trajectory(traj, window_length=3, polyorder=1)
    assert traj_smoothed.shape == traj.shape


def test_one_euro_smooth_landmarks_reduces_jitter_and_is_confidence_aware():
    from javelin_tracker.biomechanics.utils import one_euro_smooth_landmarks

    n_frames = 90
    coords = np.zeros((n_frames, 33, 3), dtype=float)

    # Synthetic signal: mostly stationary with high-frequency jitter.
    base = 0.5
    jitter = np.array([0.05 if (i % 2 == 0) else -0.05 for i in range(n_frames)], dtype=float)
    coords[:, 0, 0] = base + jitter

    conf_hi = np.ones((n_frames, 33), dtype=float)
    conf_lo = np.full((n_frames, 33), 0.2, dtype=float)

    sm_hi = one_euro_smooth_landmarks(coords, conf_hi, fps=30.0, min_cutoff_hz=1.3, beta=0.45, d_cutoff_hz=1.0)
    sm_lo = one_euro_smooth_landmarks(coords, conf_lo, fps=30.0, min_cutoff_hz=1.3, beta=0.45, d_cutoff_hz=1.0)

    raw_std = float(np.std(np.diff(coords[:, 0, 0])))
    hi_std = float(np.std(np.diff(sm_hi[:, 0, 0])))
    lo_std = float(np.std(np.diff(sm_lo[:, 0, 0])))

    assert hi_std < raw_std
    assert lo_std <= hi_std


def test_smoothing_quality_report_has_expected_keys():
    from javelin_tracker.biomechanics.utils import smoothing_quality_report

    n_frames = 20
    raw = np.zeros((n_frames, 33, 3), dtype=float)
    smooth = np.zeros((n_frames, 33, 3), dtype=float)
    raw[:, 0, 0] = np.linspace(0.0, 1.0, n_frames)
    smooth[:, 0, 0] = raw[:, 0, 0]
    conf = np.ones((n_frames, 33), dtype=float)

    report = smoothing_quality_report(raw, smooth, conf, fps=30.0, joints=[("test_joint", 0)], confidence_threshold=0.5)
    assert "per_joint" in report
    assert "aggregate" in report
    assert "test_joint" in report["per_joint"]


def test_fill_low_confidence_landmarks_interpolates():
    from javelin_tracker.biomechanics.utils.filtering import fill_low_confidence_landmarks

    n_frames = 5
    coords = np.zeros((n_frames, 33, 3), dtype=float)
    conf = np.ones((n_frames, 33), dtype=float)

    # Joint 0 drops out briefly at frame 2.
    coords[:, 0, 0] = [0.0, 1.0, 0.0, 3.0, 4.0]
    conf[:, 0] = [1.0, 1.0, 0.0, 1.0, 1.0]

    filled = fill_low_confidence_landmarks(coords, conf, confidence_threshold=0.5)
    assert filled.shape == coords.shape
    assert filled[2, 0, 0] == pytest.approx(2.0)


def test_bone_length_outlier_mask_flags_distal_joint():
    from javelin_tracker.biomechanics.utils.filtering import bone_length_outlier_mask

    n_frames = 12
    coords = np.zeros((n_frames, 33, 3), dtype=float)
    conf = np.ones((n_frames, 33), dtype=float)

    # Right shoulder (12) at origin; right elbow (14) mostly at distance ~1.
    coords[:, 12, :] = (0.0, 0.0, 0.0)
    coords[:, 14, :] = (1.0, 0.0, 0.0)
    coords[5, 14, :] = (0.1, 0.0, 0.0)  # implausibly short upper arm for one frame

    mask = bone_length_outlier_mask(coords, conf, confidence_threshold=0.5, min_samples=5)
    assert mask.shape == (n_frames, 33)
    assert bool(mask[5, 14]) is True


def test_joint_displacement_outlier_mask_flags_snap():
    from javelin_tracker.biomechanics.utils.filtering import joint_displacement_outlier_mask

    n_frames = 20
    coords = np.zeros((n_frames, 33, 3), dtype=float)
    conf = np.ones((n_frames, 33), dtype=float)

    # Joint 16 (right wrist) moves smoothly, then snaps far away for one frame.
    coords[:, 16, 0] = np.linspace(0.2, 0.3, n_frames)
    coords[:, 16, 1] = 0.5
    coords[10, 16, :] = (0.95, 0.05, 0.0)

    mask = joint_displacement_outlier_mask(
        coords,
        conf,
        confidence_threshold=0.5,
        joint_indices=(16,),
        absolute_threshold=0.10,
        min_samples=8,
    )
    assert mask.shape == (n_frames, 33)
    assert bool(mask[10, 16]) is True


def test_kalman_smooth_landmarks_rejects_large_jump():
    from javelin_tracker.biomechanics.utils.filtering import kalman_smooth_landmarks

    n_frames = 20
    coords = np.zeros((n_frames, 33, 3), dtype=float)
    conf = np.ones((n_frames, 33), dtype=float)

    # Joint 0 is steady, but has one extreme outlier.
    coords[:, 0, 0] = 0.0
    coords[10, 0, 0] = 10.0

    smoothed = kalman_smooth_landmarks(coords, conf, fps=30.0, confidence_threshold=0.5)
    assert smoothed.shape == coords.shape
    # Outlier should be strongly damped (gated).
    assert smoothed[10, 0, 0] < 2.0


def test_kalman_smooth_landmarks_relocks_after_sustained_jump():
    from javelin_tracker.biomechanics.utils.filtering import kalman_smooth_landmarks

    n_frames = 30
    coords = np.zeros((n_frames, 33, 3), dtype=float)
    conf = np.ones((n_frames, 33), dtype=float)

    # Joint 0 is steady, then permanently moves (fast delivery / scene change).
    coords[:15, 0, 0] = 0.0
    coords[15:, 0, 0] = 0.5

    smoothed = kalman_smooth_landmarks(coords, conf, fps=30.0, confidence_threshold=0.5)
    # The filter must re-lock onto the new position instead of free-running
    # on its stale velocity; allow a few frames for the reject streak.
    assert smoothed[22, 0, 0] == pytest.approx(0.5, abs=0.05)
    assert smoothed[-1, 0, 0] == pytest.approx(0.5, abs=0.05)


def test_fill_low_confidence_landmarks_skips_long_gaps():
    from javelin_tracker.biomechanics.utils.filtering import fill_low_confidence_landmarks

    n_frames = 20
    coords = np.zeros((n_frames, 33, 3), dtype=float)
    conf = np.ones((n_frames, 33), dtype=float)

    # Joint 0: short 2-frame gap (should interpolate) and long 8-frame gap
    # (should stay NaN so smoothing holds position instead of gliding).
    coords[:, 0, 0] = np.linspace(0.0, 1.9, n_frames)
    conf[3:5, 0] = 0.0
    conf[8:16, 0] = 0.0

    filled = fill_low_confidence_landmarks(
        coords, conf, confidence_threshold=0.5, max_gap_frames=3
    )
    assert np.isfinite(filled[3, 0, 0]) and np.isfinite(filled[4, 0, 0])
    assert not np.isfinite(filled[10, 0, 0])
    # Good frames are untouched.
    assert filled[0, 0, 0] == pytest.approx(coords[0, 0, 0])


def test_bone_length_invariants_report_flags_large_deviation():
    from javelin_tracker.biomechanics.pose_estimation import pipeline

    frames = []
    for i in range(12):
        # Default: missing/low-confidence landmarks.
        lms = [(0.0, 0.0, 0.0, 0.0) for _ in range(33)]
        # Left upper arm segment: left_shoulder (11) -> left_elbow (13)
        lms[11] = (0.2, 0.2, 0.0, 1.0)
        if i < 6:
            lms[13] = (0.3, 0.2, 0.0, 1.0)
        else:
            lms[13] = (0.5, 0.2, 0.0, 1.0)
        frames.append(
            {
                "frame_idx": i,
                "timestamp_ms": float(i) * 33.333,
                "landmarks": lms,
                "pose_present": True,
                "valid": True,
                "landmarks_sane": True,
                "geometry": {"roi_used": None, "input_width": 1000, "input_height": 1000, "full_width": 1000, "full_height": 1000},
            }
        )

    meta = {"fps": 30.0, "width": 1000, "height": 1000, "total_frames": 12}
    report = pipeline._bone_length_invariants_report(
        frames,
        metadata=meta,
        landmark_space="frame_norm_full",
        min_confidence=0.35,
        rel_dev_threshold=0.25,
        min_flagged_frames=5,
    )
    segs = {s.get("name"): s for s in report.get("segments", []) if isinstance(s, dict)}
    assert segs["upper_arm_left"]["flagged"] is True


def test_pose_detector_thread_safety():
    from javelin_tracker.biomechanics.pose_estimation import PoseDetector

    dummy_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    results = []

    def worker(det: PoseDetector, idx: int) -> None:
        res = det.process_frame(dummy_frame)
        results.append((idx, res["frame_idx"]))

    with PoseDetector() as detector:
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            for i in range(4):
                executor.submit(worker, detector, i)

    frame_indices = sorted(frame_idx for _, frame_idx in results)
    assert frame_indices == [0, 1, 2, 3]
