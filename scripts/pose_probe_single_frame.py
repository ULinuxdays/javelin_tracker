#!/usr/bin/env python3
"""Single-frame pose probe for deterministic debugging.

This script isolates pose inference on a single video frame while matching the
app's pose configuration (env-driven settings + PoseDetector backend).

Outputs are written under `debug_outputs/` as JSONL, with an optional annotated
PNG for quick visual verification.

Usage:
  .venv/bin/python scripts/pose_probe_single_frame.py --help
  .venv/bin/python scripts/pose_probe_single_frame.py --video debug_assets/videos/debug_good_v1_*.mp4 --frame-idx 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from javelin_tracker.biomechanics.pose_landmarks import POSE_LANDMARKS


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "debug_outputs" / "pose_probe"


SUBSET_POINTS: dict[str, int] = {
    "left_shoulder": POSE_LANDMARKS["left_shoulder"],
    "right_shoulder": POSE_LANDMARKS["right_shoulder"],
    "left_elbow": POSE_LANDMARKS["left_elbow"],
    "right_elbow": POSE_LANDMARKS["right_elbow"],
    "left_wrist": POSE_LANDMARKS["left_wrist"],
    "right_wrist": POSE_LANDMARKS["right_wrist"],
    "left_hip": POSE_LANDMARKS["left_hip"],
    "right_hip": POSE_LANDMARKS["right_hip"],
}

SUBSET_EDGES: list[tuple[str, str]] = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return float(default)
    return out if np.isfinite(out) else float(default)


def _require_cv2() -> Any:
    try:
        import cv2  # type: ignore

        return cv2
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "OpenCV is required for this command. Install dependencies: `pip install -r requirements.txt`."
        ) from exc


def _require_video_utils() -> tuple[Callable[..., Any], Callable[..., Any]]:
    try:
        from javelin_tracker.biomechanics.utils.video import extract_frames, get_video_metadata

        return extract_frames, get_video_metadata
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "Video helpers are unavailable. Ensure the project is installed (`pip install -e .`) and OpenCV is available."
        ) from exc


def _require_pose_detector() -> Any:
    try:
        from javelin_tracker.biomechanics.pose_estimation import PoseDetector

        return PoseDetector
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "PoseDetector unavailable: install optional pose dependencies (opencv-python, mediapipe)."
        ) from exc


def _get_env(name: str) -> str | None:
    try:
        from javelin_tracker.env import get_env

        return get_env(name)
    except Exception:
        # Fall back to direct environment access if the package isn't importable.
        return os.environ.get(name) or os.environ.get(f"THROWS_TRACKER_{name}") or os.environ.get(f"JAVELIN_{name}")


def _env_snapshot() -> dict[str, str | None]:
    keys = [
        "POSE_LANDMARKER_MODEL_VARIANT",
        "POSE_MIN_DETECTION_CONFIDENCE",
        "POSE_MIN_PRESENCE_CONFIDENCE",
        "POSE_MIN_TRACKING_CONFIDENCE",
        "POSE_NUM_POSES",
        "POSE_ROI",
        "POSE_SEGMENTATION",
        "POSE_OPTICAL_FLOW",
        "POSE_OPTICAL_FLOW_HIGH_CONF_MULTIPLIER",
        "POSE_ASSUMED_FPS",
        "POSE_TIME_SCALE",
    ]
    return {k: _get_env(k) for k in keys}


def _frame_stats(frame_bgr: np.ndarray) -> dict[str, Any]:
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
        return {"valid": False}

    h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    c = int(frame_bgr.shape[2]) if frame_bgr.ndim == 3 else 1
    stats: dict[str, Any] = {
        "valid": True,
        "shape": [h, w, c] if frame_bgr.ndim == 3 else [h, w],
        "dtype": str(frame_bgr.dtype),
        "min": float(np.min(frame_bgr)) if frame_bgr.size else None,
        "max": float(np.max(frame_bgr)) if frame_bgr.size else None,
        "mean": float(np.mean(frame_bgr)) if frame_bgr.size else None,
    }
    if frame_bgr.ndim == 3 and c >= 3:
        # These channel means help detect accidental RGB/BGR mismatches upstream.
        means = np.mean(frame_bgr[:, :, :3], axis=(0, 1))
        stats["channel_means_bgr"] = [float(x) for x in means.tolist()]
    return stats


def _coerce_landmark_tuple(value: Any) -> tuple[float, float, float, float]:
    if value is None:
        return (0.0, 0.0, 0.0, 0.0)
    if isinstance(value, (list, tuple)) and len(value) >= 4:
        return (_safe_float(value[0]), _safe_float(value[1]), _safe_float(value[2]), _safe_float(value[3]))
    if isinstance(value, dict):
        c = value.get("visibility", value.get("confidence", value.get("c", 0.0)))
        return (_safe_float(value.get("x")), _safe_float(value.get("y")), _safe_float(value.get("z")), _safe_float(c))
    return (0.0, 0.0, 0.0, 0.0)


def _landmark_to_pixels(lm: tuple[float, float, float, float], width: int, height: int) -> dict[str, float]:
    x, y, z, c = lm
    # Most pipelines emit normalized coords (0..1). If coords look already in px,
    # keep them as-is (this matches UI behavior).
    px = x * float(width) if 0.0 <= x <= 1.0 else x
    py = y * float(height) if 0.0 <= y <= 1.0 else y
    return {"x_px": float(px), "y_px": float(py), "z": float(z), "c": float(c)}


def _subset_landmarks(landmarks: list[Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, idx in SUBSET_POINTS.items():
        lm = _coerce_landmark_tuple(landmarks[idx]) if idx < len(landmarks) else (0.0, 0.0, 0.0, 0.0)
        out[name] = {"idx": int(idx), "x": lm[0], "y": lm[1], "z": lm[2], "c": lm[3]}
    return out


def _validate_pixel_subset(px_subset: dict[str, dict[str, Any]], width: int, height: int) -> list[str]:
    errors: list[str] = []
    for name, row in px_subset.items():
        x = row.get("x_px")
        y = row.get("y_px")
        c = row.get("c")
        if not isinstance(x, (int, float)) or not np.isfinite(x):
            errors.append(f"{name}: x_px is not finite")
            continue
        if not isinstance(y, (int, float)) or not np.isfinite(y):
            errors.append(f"{name}: y_px is not finite")
            continue
        if not (0.0 <= float(x) <= float(width)):
            errors.append(f"{name}: x_px out of range (x={float(x):.2f}, w={width})")
        if not (0.0 <= float(y) <= float(height)):
            errors.append(f"{name}: y_px out of range (y={float(y):.2f}, h={height})")
        if not isinstance(c, (int, float)) or not np.isfinite(float(c)):
            errors.append(f"{name}: confidence not finite")
    return errors


def _default_time_scale_for_backend(backend: str) -> float | None:
    # Keep behavior aligned with PosePipeline: default slow-motion timestamping
    # for the MediaPipe Tasks backend when no env override is present.
    if str(backend or "").strip().lower() == "pose_landmarker":
        return 0.5
    return None


def _compute_detector_ts_ms(*, frame_idx: int, timestamp_ms: float, backend: str) -> dict[str, Any]:
    assumed_fps_raw = _get_env("POSE_ASSUMED_FPS")
    time_scale_raw = _get_env("POSE_TIME_SCALE")

    assumed_fps: float | None = None
    time_scale: float | None = None

    if assumed_fps_raw:
        try:
            assumed_fps = float(assumed_fps_raw)
        except Exception:
            assumed_fps = None

    if time_scale_raw:
        try:
            time_scale = float(time_scale_raw)
        except Exception:
            time_scale = None

    if time_scale is None:
        time_scale = _default_time_scale_for_backend(backend)

    detector_ts_ms = float(timestamp_ms)
    if assumed_fps and assumed_fps > 0:
        detector_ts_ms = float(frame_idx) * (1000.0 / float(assumed_fps))
    if time_scale and time_scale > 0:
        detector_ts_ms = detector_ts_ms * float(time_scale)

    return {
        "timestamp_ms_decode": float(timestamp_ms),
        "timestamp_ms_detector": float(detector_ts_ms),
        "assumed_fps": float(assumed_fps) if assumed_fps is not None else None,
        "time_scale": float(time_scale) if time_scale is not None else None,
    }


def _annotate_frame(
    frame_bgr: np.ndarray,
    *,
    subset_px: dict[str, dict[str, Any]],
    edges: list[tuple[str, str]] = SUBSET_EDGES,
    min_conf: float = 0.25,
) -> np.ndarray:
    cv2 = _require_cv2()
    annotated = frame_bgr.copy()

    def _pt(name: str) -> tuple[int, int] | None:
        row = subset_px.get(name) or {}
        c = _safe_float(row.get("c"), 0.0)
        if c < float(min_conf):
            return None
        x = _safe_float(row.get("x_px"), float("nan"))
        y = _safe_float(row.get("y_px"), float("nan"))
        if not np.isfinite(x) or not np.isfinite(y):
            return None
        return (int(round(x)), int(round(y)))

    # Edges first.
    for a, b in edges:
        p1 = _pt(a)
        p2 = _pt(b)
        if not p1 or not p2:
            continue
        cv2.line(annotated, p1, p2, (255, 160, 0), 2, cv2.LINE_AA)

    # Joints.
    for name in SUBSET_POINTS:
        pt = _pt(name)
        if not pt:
            continue
        cv2.circle(annotated, pt, 6, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(annotated, pt, 8, (15, 23, 42), 2, cv2.LINE_AA)
        cv2.putText(
            annotated,
            name.replace("_", " "),
            (pt[0] + 8, pt[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )

    return annotated


@dataclass(frozen=True)
class ProbeResult:
    payload: dict[str, Any]
    out_dir: Path
    jsonl_path: Path
    annotated_path: Path | None


def probe_single_frame(
    video_path: Path,
    *,
    frame_idx: int = 0,
    out_dir: Path | None = None,
    write_annotated: bool = False,
    auto_seek_pose: bool = False,
    max_seek_frames: int = 300,
) -> ProbeResult:
    if not video_path.exists():
        raise SystemExit(f"Video not found: {video_path}")

    extract_frames, get_video_metadata = _require_video_utils()
    PoseDetector = _require_pose_detector()

    meta = dict(get_video_metadata(video_path))
    width = int(meta.get("width") or 0)
    height = int(meta.get("height") or 0)
    fps = float(meta.get("fps") or 0.0)

    if width <= 0 or height <= 0:
        raise SystemExit(f"Invalid video metadata (width/height): {meta}")
    if fps <= 0:
        fps = 30.0

    resolved_out_dir = out_dir or (DEFAULT_OUT_DIR / video_path.stem)
    resolved_out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = resolved_out_dir / f"frame_{int(frame_idx):06d}.jsonl"

    used_frame_idx: int | None = None
    used_ts_ms: float | None = None
    used_frame: np.ndarray | None = None

    frames_iter = iter(extract_frames(video_path, fps=fps))

    # Decode until the requested frame index.
    for idx, ts_ms, frame_bgr in frames_iter:
        if int(idx) < int(frame_idx):
            continue
        used_frame_idx = int(idx)
        used_ts_ms = float(ts_ms)
        used_frame = frame_bgr
        break

    if used_frame is None or used_frame_idx is None or used_ts_ms is None:
        raise SystemExit(f"Unable to read frame {frame_idx} from: {video_path}")

    # Run inference (optional seek forward until pose is detected).
    annotated_path: Path | None = None
    with PoseDetector() as detector:
        backend = str(getattr(detector, "_backend", "") or "")
        seek_count = 0
        while True:
            frame_stats = _frame_stats(used_frame)
            ts_info = _compute_detector_ts_ms(frame_idx=used_frame_idx, timestamp_ms=used_ts_ms, backend=backend)
            result = detector.process_frame(used_frame, timestamp_ms=ts_info["timestamp_ms_detector"])

            landmarks = result.get("landmarks") if isinstance(result, dict) else None
            landmarks_list = list(landmarks) if isinstance(landmarks, Iterable) else []
            n_landmarks = int(len(landmarks_list))
            confs = np.array([_coerce_landmark_tuple(lm)[3] for lm in landmarks_list], dtype=float) if landmarks_list else np.zeros((0,))
            has_pose = bool(confs.size and np.any(np.isfinite(confs) & (confs > 0.0)))

            if has_pose or not auto_seek_pose:
                break
            seek_count += 1
            if seek_count >= int(max(1, max_seek_frames)):
                break

            # Seek forward one decoded frame (continue from the current capture position).
            advanced = False
            for idx, ts_ms, frame_bgr in frames_iter:
                used_frame_idx = int(idx)
                used_ts_ms = float(ts_ms)
                used_frame = frame_bgr
                advanced = True
                break
            if not advanced or used_frame is None or used_ts_ms is None:
                break

        subset_raw = _subset_landmarks(landmarks_list)
        subset_px: dict[str, dict[str, Any]] = {}
        for name, raw in subset_raw.items():
            lm = (raw["x"], raw["y"], raw["z"], raw["c"])
            subset_px[name] = {"idx": raw["idx"], **_landmark_to_pixels(lm, width, height)}

        validation_errors = _validate_pixel_subset(subset_px, width, height)

        # Add additional “range sanity” checks for normalized coords.
        normalized_issues: list[str] = []
        for name, raw in subset_raw.items():
            x = float(raw.get("x") or 0.0)
            y = float(raw.get("y") or 0.0)
            c = float(raw.get("c") or 0.0)
            if c <= 0:
                continue
            if not (-0.25 <= x <= 1.25):
                normalized_issues.append(f"{name}: x out of expected normalized range ({x:.3f})")
            if not (-0.25 <= y <= 1.25):
                normalized_issues.append(f"{name}: y out of expected normalized range ({y:.3f})")

        payload: dict[str, Any] = {
            "probe": "pose_probe_single_frame",
            "generated_at": _now_iso(),
            "video_path": str(video_path),
            "video_metadata": meta,
            "frame_requested_idx": int(frame_idx),
            "frame_used_idx": int(used_frame_idx),
            "timestamp_ms": ts_info,
            "pose_backend": backend,
            "env": _env_snapshot(),
            "frame_stats": frame_stats,
            "detector_result": {
                "detector_frame_idx": int(result.get("frame_idx")) if isinstance(result, dict) and result.get("frame_idx") is not None else None,
                "pose_confidence_avg": _safe_float(result.get("pose_confidence_avg"), 0.0) if isinstance(result, dict) else 0.0,
                "person_bbox": result.get("person_bbox") if isinstance(result, dict) else None,
                "has_pose": bool(has_pose),
                "n_landmarks": int(n_landmarks),
            },
            "subset_landmarks_raw": subset_raw,
            "subset_landmarks_px": subset_px,
            "validation_errors": validation_errors + normalized_issues,
        }

        _write_jsonl(jsonl_path, payload)

        if write_annotated:
            annotated = _annotate_frame(used_frame, subset_px=subset_px)
            annotated_path = resolved_out_dir / f"frame_{int(used_frame_idx):06d}_annotated.png"
            cv2 = _require_cv2()
            cv2.imwrite(str(annotated_path), annotated)

    return ProbeResult(payload=payload, out_dir=resolved_out_dir, jsonl_path=jsonl_path, annotated_path=annotated_path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run pose inference on a single frame and dump debug artifacts.")
    p.add_argument("--video", required=True, help="Path to the debug clip (e.g. debug_assets/videos/debug_good_v1_*.mp4).")
    p.add_argument("--frame-idx", type=int, default=0, help="Video frame index to probe (0-based).")
    p.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (default: debug_outputs/pose_probe/<video_stem>/).",
    )
    p.add_argument("--write-annotated", action="store_true", help="Write a single annotated PNG to disk.")
    p.add_argument(
        "--auto-seek-pose",
        action="store_true",
        help="If the selected frame has no pose, seek forward until a pose is detected (deterministic).",
    )
    p.add_argument("--max-seek-frames", type=int, default=300, help="Max frames to scan when --auto-seek-pose is enabled.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    video_path = Path(args.video).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else None

    result = probe_single_frame(
        video_path,
        frame_idx=int(args.frame_idx),
        out_dir=out_dir,
        write_annotated=bool(args.write_annotated),
        auto_seek_pose=bool(args.auto_seek_pose),
        max_seek_frames=int(args.max_seek_frames),
    )

    errors = result.payload.get("validation_errors") if isinstance(result.payload, dict) else None
    has_errors = bool(errors)
    has_pose = bool(result.payload.get("detector_result", {}).get("has_pose")) if isinstance(result.payload, dict) else False

    print(f"Wrote: {result.jsonl_path}")
    if result.annotated_path:
        print(f"Annotated: {result.annotated_path}")
    if not has_pose:
        print("Pose not detected on the probed frame (all confidences are zero).", file=sys.stderr)
    if has_errors:
        print("Validation errors detected:", file=sys.stderr)
        for err in errors or []:
            print(f"- {err}", file=sys.stderr)

    # Acceptance criteria: pose present + pixel coords in range.
    return 0 if (has_pose and not has_errors) else 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
