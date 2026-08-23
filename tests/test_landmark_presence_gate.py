import json
from pathlib import Path

import numpy as np
import pytest

from javelin_tracker.biomechanics.pose_landmarks import POSE_LANDMARKS

pytest.importorskip("cv2")
pytest.importorskip("mediapipe")


def _fake_video_setup(monkeypatch, tmp_path: Path, *, n_frames: int = 3) -> None:
    from javelin_tracker.biomechanics.pose_estimation import pipeline

    monkeypatch.setattr(
        pipeline,
        "validate_video_readable",
        lambda p: {"total_frames": n_frames, "width": 4, "height": 4, "fps": 30.0},
    )
    monkeypatch.setattr(
        pipeline,
        "get_video_metadata",
        lambda p: {"fps": 30.0, "total_frames": n_frames, "width": 4, "height": 4},
    )

    def fake_extract(path, fps):
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        for i in range(n_frames):
            yield i, float(i) * (1000.0 / 30.0), frame

    monkeypatch.setattr(pipeline, "extract_frames", fake_extract)


def test_pose_pipeline_writes_strict_json_and_sanitizes_nonfinite(monkeypatch, tmp_path: Path) -> None:
    from javelin_tracker.biomechanics.pose_estimation import pipeline

    _fake_video_setup(monkeypatch, tmp_path, n_frames=2)
    video = tmp_path / "vid.mp4"
    video.write_bytes(b"dummy")

    class FakeDetector:
        def __init__(self):
            self.count = 0

        def process_frame(self, frame, *, timestamp_ms=None):
            idx = self.count
            self.count += 1
            landmarks = [(0.1, 0.2, 0.0, 1.0) for _ in range(33)]
            # Ensure left/right shoulders have a stable order for mirror diagnostics.
            landmarks[POSE_LANDMARKS["left_shoulder"]] = (0.75, 0.25, 0.0, 1.0)
            landmarks[POSE_LANDMARKS["right_shoulder"]] = (0.25, 0.25, 0.0, 1.0)
            if idx == 0:
                # Inject non-finite values that must be sanitized before JSON write.
                landmarks[POSE_LANDMARKS["nose"]] = (float("nan"), 0.2, 0.0, 1.0)
            return {"frame_idx": idx, "timestamp": 0.0, "landmarks": landmarks, "hands_data": {"left": [], "right": []}, "pose_confidence_avg": 1.0}

        def close(self):
            pass

    # Force smoothing output to contain a NaN to validate post-processing sanitization.
    def fake_smooth(arr, **_kwargs):
        out = np.array(arr, dtype=float, copy=True)
        out[0, 1, 0] = float("nan")
        return out

    monkeypatch.setattr(pipeline, "PoseDetector", FakeDetector)
    monkeypatch.setattr(pipeline, "smooth_landmarks", fake_smooth)
    monkeypatch.setattr(pipeline, "kalman_smooth_landmarks", lambda coords, conf, **_: coords)
    monkeypatch.setattr(pipeline, "fill_low_confidence_landmarks", lambda coords, conf, **_: coords)
    monkeypatch.setattr(pipeline, "bone_length_outlier_mask", lambda *a, **k: np.zeros((2, 33), dtype=bool))
    monkeypatch.setattr(pipeline, "joint_displacement_outlier_mask", lambda *a, **k: np.zeros((2, 33), dtype=bool))

    p = pipeline.PosePipeline()
    result = p.process_video(video, "vid1", tmp_path)
    assert result["status"] == "success"

    output = Path(result["output_path"])
    text = output.read_text(encoding="utf-8")
    assert "NaN" not in text

    payload = json.loads(text)
    assert payload["video_id"] == "vid1"
    assert len(payload["frames"]) == 2
    assert len(payload["frames"][0]["landmarks"]) == 33

    report_path = output.parent / "confidence_report.json"
    assert report_path.exists()
    report_text = report_path.read_text(encoding="utf-8")
    assert "NaN" not in report_text
    report = json.loads(report_text)
    assert report["video_id"] == "vid1"
    assert "counts" in report
    assert "bone_length_invariants" in report
    bli = report["bone_length_invariants"]
    assert bli.get("unit") == "px"
    assert isinstance(bli.get("segments"), list)
    mirror = report.get("mirror_consistency") or {}
    shoulders = (mirror.get("pairs") or {}).get("shoulders") or {}
    assert shoulders.get("majority_relation") == ">"
    assert float(shoulders.get("majority_fraction") or 0.0) == 1.0
    assert int(shoulders.get("relation_flips") or 0) == 0


def test_pose_pipeline_errors_after_too_many_missing_frames(monkeypatch, tmp_path: Path) -> None:
    from javelin_tracker.biomechanics.pose_estimation import pipeline

    _fake_video_setup(monkeypatch, tmp_path, n_frames=5)
    video = tmp_path / "vid.mp4"
    video.write_bytes(b"dummy")

    # Trigger a quick failure for the test.
    monkeypatch.setenv("THROWS_TRACKER_POSE_MAX_CONSECUTIVE_MISSING_FRAMES", "2")

    class FakeDetector:
        def __init__(self):
            self.count = 0

        def process_frame(self, frame, *, timestamp_ms=None):
            idx = self.count
            self.count += 1
            # All-zero confidences => no pose present.
            landmarks = [(0.0, 0.0, 0.0, 0.0) for _ in range(33)]
            return {"frame_idx": idx, "timestamp": 0.0, "landmarks": landmarks, "hands_data": {"left": [], "right": []}, "pose_confidence_avg": 0.0}

        def close(self):
            pass

    monkeypatch.setattr(pipeline, "PoseDetector", FakeDetector)
    monkeypatch.setattr(pipeline, "smooth_landmarks", lambda coords_array, **_: coords_array)

    p = pipeline.PosePipeline()
    result = p.process_video(video, "vid_missing", tmp_path)
    assert result["status"] == "error"
    assert "untrackable" in str(result.get("error", "")).lower()

    output = Path(result["output_path"])
    text = output.read_text(encoding="utf-8")
    assert "NaN" not in text
    payload = json.loads(text)
    assert payload.get("error")

    report_path = output.parent / "confidence_report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["video_id"] == "vid_missing"
