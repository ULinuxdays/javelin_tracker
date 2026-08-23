from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from javelin_tracker.biomechanics.pose_landmarks import POSE_LANDMARKS


def test_pose_probe_frame_stats_reports_channels() -> None:
    import scripts.pose_probe_single_frame as probe

    frame = np.zeros((10, 20, 3), dtype=np.uint8)
    frame[:, :, 0] = 10
    frame[:, :, 1] = 20
    frame[:, :, 2] = 30
    stats = probe._frame_stats(frame)

    assert stats["valid"] is True
    assert stats["shape"] == [10, 20, 3]
    assert stats["dtype"] == "uint8"
    assert stats["channel_means_bgr"] == [10.0, 20.0, 30.0]


def test_pose_probe_detector_timestamp_respects_env(monkeypatch) -> None:
    import scripts.pose_probe_single_frame as probe

    monkeypatch.setenv("THROWS_TRACKER_POSE_ASSUMED_FPS", "50")
    monkeypatch.setenv("THROWS_TRACKER_POSE_TIME_SCALE", "0.25")

    out = probe._compute_detector_ts_ms(frame_idx=10, timestamp_ms=1234.0, backend="pose_landmarker")
    # assumed fps overrides decode timestamp: frame_idx * (1000/fps)
    assert out["timestamp_ms_detector"] == 10 * (1000.0 / 50.0) * 0.25
    assert out["assumed_fps"] == 50.0
    assert out["time_scale"] == 0.25


def test_pose_probe_single_frame_writes_jsonl(monkeypatch, tmp_path: Path) -> None:
    import scripts.pose_probe_single_frame as probe

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not-a-real-video")

    def fake_get_video_metadata(_path: Path):
        return {"width": 100, "height": 50, "fps": 30.0, "total_frames": 2}

    def fake_extract_frames(_path: Path, fps: float = 30.0):
        assert fps == 30.0
        frame0 = np.zeros((50, 100, 3), dtype=np.uint8)
        frame1 = np.zeros((50, 100, 3), dtype=np.uint8)
        yield 0, 0.0, frame0
        yield 1, 33.33, frame1

    class FakePoseDetector:
        _backend = "pose_landmarker"

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def process_frame(self, frame_bgr, *, timestamp_ms=None):
            # 33 landmarks, normalized coords.
            landmarks = [(0.0, 0.0, 0.0, 0.0) for _ in range(33)]
            # Put a couple of joints inside [0..1] with non-zero confidence.
            landmarks[POSE_LANDMARKS["right_shoulder"]] = (0.5, 0.4, 0.0, 0.9)
            landmarks[POSE_LANDMARKS["right_wrist"]] = (0.7, 0.6, 0.0, 0.9)
            return {
                "frame_idx": 0,
                "timestamp": 0.0,
                "landmarks": landmarks,
                "hands_data": {"left": [], "right": []},
                "pose_confidence_avg": 0.1,
                "person_bbox": (0, 0, 100, 50),
            }

    monkeypatch.setattr(probe, "_require_video_utils", lambda: (fake_extract_frames, fake_get_video_metadata))
    monkeypatch.setattr(probe, "_require_pose_detector", lambda: FakePoseDetector)

    out_dir = tmp_path / "out"
    result = probe.probe_single_frame(video, frame_idx=0, out_dir=out_dir, write_annotated=False)

    assert result.jsonl_path.exists()
    lines = result.jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["detector_result"]["has_pose"] is True
    assert payload["video_metadata"]["width"] == 100
    assert "subset_landmarks_px" in payload
