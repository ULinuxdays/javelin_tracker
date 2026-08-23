from __future__ import annotations

from typing import Any

from javelin_tracker.biomechanics.pose_landmarks import POSE_LANDMARKS


def test_landmark_to_pixels_detects_normalized_and_pixels() -> None:
    from scripts import crosshair_overlay_proof as script

    # Normalized-like.
    out = script._landmark_to_pixels((0.5, 0.25, 0.0, 0.9), width=200, height=100)
    assert out is not None
    assert out["space"] == "ImageNorm"
    assert out["x_px"] == 100.0
    assert out["y_px"] == 25.0

    # Slightly out-of-range normalized should still be treated as normalized.
    out2 = script._landmark_to_pixels((-0.1, 1.1, 0.0, 0.9), width=200, height=100)
    assert out2 is not None
    assert out2["space"] == "ImageNorm"

    # Pixel-like.
    out3 = script._landmark_to_pixels((120.0, 55.0, 0.0, 0.9), width=200, height=100)
    assert out3 is not None
    assert out3["space"] == "FramePx"
    assert out3["x_px"] == 120.0
    assert out3["y_px"] == 55.0


def test_choose_frames_picks_fast_motion_frame() -> None:
    from scripts import crosshair_overlay_proof as script

    def _frame(i: int, x: float, y: float, c: float = 1.0) -> dict[str, Any]:
        lm = [(0.0, 0.0, 0.0, 0.0) for _ in range(33)]
        lm[POSE_LANDMARKS["right_wrist"]] = (x, y, 0.0, c)
        # also require left_shoulder and right_elbow for frame_ok
        lm[POSE_LANDMARKS["left_shoulder"]] = (0.5, 0.5, 0.0, 1.0)
        lm[POSE_LANDMARKS["right_elbow"]] = (0.5, 0.5, 0.0, 1.0)
        return {"frame_idx": i, "pose_present": True, "valid": True, "landmarks": lm}

    frames = []
    # Wrist moves slowly, then a big jump at frame 5.
    for i in range(10):
        if i == 5:
            frames.append(_frame(i, 0.9, 0.9))
        else:
            frames.append(_frame(i, 0.1 + 0.01 * i, 0.2))

    specs = script._parse_landmarks("left_shoulder,right_elbow,right_wrist")
    fast_joint = script._parse_landmarks("right_wrist")[0]
    chosen = script._choose_frames(frames, specs, width=1000, height=500, min_conf=0.25, fast_joint=fast_joint)
    assert chosen["start"] == 0
    assert chosen["fast"] == 5
