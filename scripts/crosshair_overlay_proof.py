#!/usr/bin/env python3
"""Crosshair overlay proof for landmark-to-pixel conversion.

Purpose
  Generate simple, high-contrast overlay PNGs that make it obvious whether the
  landmark → pixel conversion is correct.

Inputs
  - A decoded video file (e.g. the uploaded raw.mp4)
  - A pose payload with per-frame landmarks (pose_data.json)

Outputs (default)
  debug_outputs/crosshair_overlay/<video_stem>/<run_id>/
    - manifest.json
    - frames.jsonl
    - frame_000123_crosshair.png

Usage
  .venv/bin/python scripts/crosshair_overlay_proof.py \\
    --video data/biomechanics/videos/<session_id>/raw.mp4 \\
    --pose-json data/biomechanics/videos/<job_id>/pose_data.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from javelin_tracker.biomechanics.pose_landmarks import POSE_LANDMARKS


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_ROOT = REPO_ROOT / "debug_outputs" / "crosshair_overlay"


# Minimal, coach-relevant joints. (MediaPipe Pose indices.)
LANDMARKS: dict[str, int] = {
    name: POSE_LANDMARKS[name]
    for name in (
        "nose",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    )
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slug(text: str) -> str:
    s = (text or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "unknown"


def _require_cv2() -> Any:
    try:
        import cv2  # type: ignore

        return cv2
    except Exception as exc:  # pragma: no cover
        raise SystemExit("OpenCV is required. Install dependencies: `pip install -r requirements.txt`.") from exc


def _finite_float(value: object) -> float | None:
    try:
        f = float(value)  # type: ignore[arg-type]
    except Exception:
        return None
    return f if np.isfinite(f) else None


def _as_int(value: object, default: int | None = None) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except Exception:
        return default


def _landmark_to_pixels(
    landmark: Iterable[object] | dict[str, object] | None,
    *,
    width: int,
    height: int,
) -> dict[str, object] | None:
    if landmark is None:
        return None
    x = y = z = c = None
    if isinstance(landmark, dict):
        x = _finite_float(landmark.get("x"))
        y = _finite_float(landmark.get("y"))
        z = _finite_float(landmark.get("z"))
        c = _finite_float(landmark.get("visibility", landmark.get("confidence", landmark.get("c"))))
    else:
        try:
            items = list(landmark)
        except Exception:
            return None
        if len(items) < 2:
            return None
        x = _finite_float(items[0])
        y = _finite_float(items[1])
        z = _finite_float(items[2]) if len(items) > 2 else 0.0
        c = _finite_float(items[3]) if len(items) > 3 else 1.0

    if x is None or y is None:
        return None
    conf = float(c) if c is not None else 0.0

    # Heuristic space detection:
    # - Treat values near the normalized range as normalized (including small off-screen excursions).
    # - Otherwise, treat them as pixels.
    if (-0.5 <= float(x) <= 1.5) and (-0.5 <= float(y) <= 1.5):
        space = "ImageNorm"
        x_px = float(x) * float(width)
        y_px = float(y) * float(height)
    else:
        space = "FramePx"
        x_px = float(x)
        y_px = float(y)

    return {
        "x_raw": float(x),
        "y_raw": float(y),
        "z_raw": float(z) if z is not None else 0.0,
        "confidence": float(conf),
        "space": space,
        "x_px": float(x_px),
        "y_px": float(y_px),
    }


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def _write_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")


@dataclass(frozen=True)
class _LmSpec:
    name: str
    index: int


def _parse_landmarks(value: str) -> list[_LmSpec]:
    raw = [t.strip() for t in (value or "").split(",") if t.strip()]
    out: list[_LmSpec] = []
    for token in raw:
        if token.isdigit():
            idx = int(token)
            out.append(_LmSpec(name=f"lm_{idx}", index=idx))
            continue
        key = _slug(token)
        if key not in LANDMARKS:
            raise SystemExit(f"Unknown landmark '{token}'. Known: {', '.join(sorted(LANDMARKS))} (or pass an index).")
        out.append(_LmSpec(name=key, index=int(LANDMARKS[key])))
    if not out:
        raise SystemExit("No landmarks provided.")
    # Keep stable ordering; remove duplicates.
    seen: set[int] = set()
    uniq: list[_LmSpec] = []
    for spec in out:
        if spec.index in seen:
            continue
        seen.add(spec.index)
        uniq.append(spec)
    return uniq


def _frame_ok(frame: dict[str, Any], specs: list[_LmSpec], *, min_conf: float) -> bool:
    if not isinstance(frame, dict):
        return False
    if frame.get("pose_present") is False:
        return False
    landmarks = frame.get("landmarks")
    if not isinstance(landmarks, list) or len(landmarks) != 33:
        return False
    for spec in specs:
        if not (0 <= int(spec.index) < len(landmarks)):
            return False
        lm = _landmark_to_pixels(landmarks[int(spec.index)], width=1, height=1)  # width/height irrelevant for conf
        if not lm:
            return False
        if float(lm.get("confidence") or 0.0) < float(min_conf):
            return False
    return True


def _choose_frames(
    pose_frames: list[dict[str, Any]],
    specs: list[_LmSpec],
    *,
    width: int,
    height: int,
    min_conf: float,
    fast_joint: _LmSpec,
) -> dict[str, int]:
    # Start: first frame where all requested landmarks are present (confidence gated).
    start = None
    end = None
    for fr in pose_frames:
        idx = _as_int(fr.get("frame_idx"))
        if idx is None:
            continue
        if _frame_ok(fr, specs, min_conf=min_conf):
            if start is None:
                start = idx
            end = idx

    if start is None:
        # Fall back to the first frame index in the file.
        start = _as_int(pose_frames[0].get("frame_idx"), 0) if pose_frames else 0
    if end is None:
        end = _as_int(pose_frames[-1].get("frame_idx"), start) if pose_frames else start

    mid = int(round((int(start) + int(end)) / 2))

    # Fast-motion: max per-frame displacement for the chosen joint.
    best_idx = None
    best_disp = -1.0
    prev_xy: tuple[float, float] | None = None
    prev_frame_idx: int | None = None
    for fr in pose_frames:
        idx = _as_int(fr.get("frame_idx"))
        if idx is None:
            continue
        landmarks = fr.get("landmarks")
        if not isinstance(landmarks, list) or len(landmarks) != 33:
            continue
        if not (0 <= fast_joint.index < len(landmarks)):
            continue
        lm = _landmark_to_pixels(landmarks[fast_joint.index], width=width, height=height)
        if not lm:
            continue
        conf = float(lm.get("confidence") or 0.0)
        if conf < float(min_conf):
            prev_xy = None
            prev_frame_idx = None
            continue
        x_px = _finite_float(lm.get("x_px"))
        y_px = _finite_float(lm.get("y_px"))
        if x_px is None or y_px is None:
            prev_xy = None
            prev_frame_idx = None
            continue
        if prev_xy is not None and prev_frame_idx is not None:
            disp = float(np.hypot(float(x_px) - prev_xy[0], float(y_px) - prev_xy[1]))
            if np.isfinite(disp) and disp > best_disp:
                best_disp = disp
                best_idx = int(idx)
        prev_xy = (float(x_px), float(y_px))
        prev_frame_idx = int(idx)

    fast = best_idx if best_idx is not None else int(mid)
    return {"start": int(start), "mid": int(mid), "fast": int(fast)}


def _decode_frame(video_path: Path, frame_idx: int) -> tuple[np.ndarray, float]:
    cv2 = _require_cv2()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        if not ok or frame is None or getattr(frame, "size", 0) == 0:
            raise RuntimeError(f"Unable to decode frame {frame_idx} from {video_path}")
        ts = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        return frame, ts
    finally:
        cap.release()


def _draw_crosshair(
    image_bgr: np.ndarray,
    *,
    x: int,
    y: int,
    color_bgr: tuple[int, int, int],
    size: int = 14,
    thickness: int = 2,
) -> None:
    cv2 = _require_cv2()
    h, w = int(image_bgr.shape[0]), int(image_bgr.shape[1])
    x = int(max(0, min(x, w - 1)))
    y = int(max(0, min(y, h - 1)))
    s = int(max(3, size))
    t = int(max(1, thickness))
    cv2.line(image_bgr, (x - s, y), (x + s, y), color_bgr, t, cv2.LINE_AA)
    cv2.line(image_bgr, (x, y - s), (x, y + s), color_bgr, t, cv2.LINE_AA)
    cv2.circle(image_bgr, (x, y), 3, (0, 0, 0), 2, cv2.LINE_AA)


def _draw_label(
    image_bgr: np.ndarray,
    *,
    x: int,
    y: int,
    text: str,
    color_bgr: tuple[int, int, int],
) -> None:
    cv2 = _require_cv2()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (tw, th), _baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 6
    x0 = int(x + 10)
    y0 = int(y - 10)
    # Keep label in bounds.
    h, w = int(image_bgr.shape[0]), int(image_bgr.shape[1])
    x0 = int(max(0, min(x0, w - tw - pad * 2)))
    y0 = int(max(th + pad, min(y0, h - pad)))
    bg_x1 = int(x0 + tw + pad * 2)
    bg_y1 = int(y0 - th - pad * 2)
    cv2.rectangle(image_bgr, (x0, y0), (bg_x1, bg_y1), (15, 23, 42), -1)
    cv2.rectangle(image_bgr, (x0, y0), (bg_x1, bg_y1), color_bgr, 1)
    cv2.putText(image_bgr, text, (x0 + pad, y0 - pad), font, scale, (248, 250, 252), thickness, cv2.LINE_AA)


def _color_for_landmark(name: str) -> tuple[int, int, int]:
    # BGR colors.
    palette = [
        (0, 255, 255),  # yellow
        (0, 220, 120),  # green
        (255, 200, 0),  # cyan-ish
        (255, 0, 120),  # magenta-ish
        (0, 128, 255),  # orange-ish
    ]
    idx = sum(ord(c) for c in (name or "")) % len(palette)
    return palette[idx]


def _frame_record_by_index(pose_frames: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for fr in pose_frames:
        if not isinstance(fr, dict):
            continue
        idx = _as_int(fr.get("frame_idx"))
        if idx is None:
            continue
        out[int(idx)] = fr
    return out


def _expand_sequence(center: int, *, length: int, max_frame: int) -> list[int]:
    if length <= 0:
        return []
    # Include some pre-motion frames.
    before = int(max(0, min(length - 1, round(length * 0.35))))
    start = int(max(0, center - before))
    end = int(min(max_frame, start + length - 1))
    start = int(max(0, end - length + 1))
    return list(range(start, end + 1))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True, help="Path to the original video (raw.mp4).")
    p.add_argument("--pose-json", required=True, help="Path to pose_data.json (per-frame landmarks).")
    p.add_argument("--out-dir", default=None, help="Output directory (default: debug_outputs/crosshair_overlay/<video_stem>/<run_id>/).")
    p.add_argument(
        "--landmarks",
        default="left_shoulder,right_elbow,right_wrist",
        help=f"Comma-separated landmark names or indices (default: left_shoulder,right_elbow,right_wrist). Known: {', '.join(sorted(LANDMARKS))}.",
    )
    p.add_argument("--min-conf", type=float, default=0.25, help="Minimum confidence to draw a landmark.")
    p.add_argument("--frames", default=None, help="Comma-separated explicit frame indices to export (overrides auto selection).")
    p.add_argument("--fast-joint", default="right_wrist", help="Landmark used to find the fast-motion frame (name or index).")
    p.add_argument("--sequence", action="store_true", help="Also export a consecutive frame sequence around the fast-motion frame.")
    p.add_argument("--sequence-len", type=int, default=50, help="Number of frames to export when --sequence is set.")
    args = p.parse_args(argv)

    video_path = Path(args.video).expanduser().resolve()
    pose_path = Path(args.pose_json).expanduser().resolve()
    if not video_path.exists():
        raise SystemExit(f"Video not found: {video_path}")
    if not pose_path.exists():
        raise SystemExit(f"Pose JSON not found: {pose_path}")

    try:
        from javelin_tracker.biomechanics.utils.video import get_video_metadata
    except Exception as exc:  # pragma: no cover
        raise SystemExit("Project video utilities unavailable; ensure the repo is importable.") from exc

    video_meta = dict(get_video_metadata(video_path))
    width = int(video_meta.get("width") or 0)
    height = int(video_meta.get("height") or 0)
    if width <= 0 or height <= 0:
        raise SystemExit(f"Invalid video metadata: {video_meta}")

    pose_payload = _load_json(pose_path)
    pose_meta = pose_payload.get("video_metadata") if isinstance(pose_payload, dict) else None
    pose_frames = pose_payload.get("frames") if isinstance(pose_payload, dict) else None
    if not isinstance(pose_frames, list) or not pose_frames:
        raise SystemExit("pose_data.json missing 'frames'.")

    specs = _parse_landmarks(str(args.landmarks))
    fast_joint = _parse_landmarks(str(args.fast_joint))[0]

    frames_by_idx = _frame_record_by_index([fr for fr in pose_frames if isinstance(fr, dict)])
    max_frame = max(frames_by_idx.keys()) if frames_by_idx else 0

    explicit_frames: list[int] | None = None
    if args.frames:
        parsed: list[int] = []
        for tok in str(args.frames).split(","):
            tok = tok.strip()
            if not tok:
                continue
            if not tok.isdigit():
                raise SystemExit("--frames must be comma-separated integers.")
            parsed.append(int(tok))
        explicit_frames = sorted(set(parsed))

    selected: list[int] = []
    auto_frames: dict[str, int] | None = None
    if explicit_frames is not None:
        selected = list(explicit_frames)
    else:
        auto_frames = _choose_frames(
            [fr for fr in pose_frames if isinstance(fr, dict)],
            specs,
            width=width,
            height=height,
            min_conf=float(args.min_conf),
            fast_joint=fast_joint,
        )
        selected = [auto_frames["start"], auto_frames["mid"], auto_frames["fast"]]

    if args.sequence:
        if auto_frames is None:
            # If the user passed explicit frames, center the sequence on the last one.
            center = int(selected[-1]) if selected else 0
        else:
            center = int(auto_frames["fast"])
        seq = _expand_sequence(center, length=int(args.sequence_len), max_frame=int(max_frame))
        selected = sorted(set(selected + seq))

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (DEFAULT_OUT_ROOT / _slug(video_path.stem) / run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_log = out_dir / "frames.jsonl"

    manifest = {
        "tool": "crosshair_overlay_proof",
        "generated_at": _now_iso(),
        "video_path": str(video_path),
        "pose_json_path": str(pose_path),
        "video_metadata": video_meta,
        "pose_video_metadata": pose_meta,
        "min_conf": float(args.min_conf),
        "landmarks": [{"name": s.name, "index": int(s.index)} for s in specs],
        "fast_joint": {"name": fast_joint.name, "index": int(fast_joint.index)},
        "frame_selection": {"explicit": explicit_frames, "auto": auto_frames},
        "selected_frames": selected,
        "notes": [
            "If crosshairs are consistently offset: check width/height source, ROI remap, and any UI letterboxing.",
            "If crosshairs are mirrored: check horizontal/vertical flips.",
            "If crosshairs jump intermittently: inspect confidence drops and possible identity swaps.",
        ],
    }
    _write_json(out_dir / "manifest.json", manifest)

    cv2 = _require_cv2()
    exported = 0
    for frame_idx in selected:
        fr = frames_by_idx.get(int(frame_idx))
        if not fr:
            continue
        landmarks = fr.get("landmarks")
        if not isinstance(landmarks, list) or len(landmarks) != 33:
            continue

        frame_bgr, ts_ms = _decode_frame(video_path, int(frame_idx))
        fh, fw = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        if fw != width or fh != height:
            # Prefer the decoded frame size for pixel conversion (authoritative).
            width = int(fw)
            height = int(fh)

        out = frame_bgr.copy()
        # Frame header.
        header = f"frame={int(frame_idx)}  t_ms={ts_ms:.1f}  size={fw}x{fh}"
        cv2.putText(out, header, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (248, 250, 252), 2, cv2.LINE_AA)
        cv2.putText(out, header, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 23, 42), 1, cv2.LINE_AA)

        per_frame: dict[str, Any] = {
            "frame_idx": int(frame_idx),
            "timestamp_ms_decode": float(ts_ms),
            "video_size_px": {"width": int(fw), "height": int(fh)},
            "pose_present": bool(fr.get("pose_present", True)),
            "valid": bool(fr.get("valid", True)),
            "geometry": fr.get("geometry"),
            "person_bbox": fr.get("person_bbox"),
            "landmarks": {},
        }

        for spec in specs:
            if not (0 <= spec.index < len(landmarks)):
                continue
            lm = _landmark_to_pixels(landmarks[int(spec.index)], width=fw, height=fh)
            if not lm:
                continue
            conf = float(lm.get("confidence") or 0.0)
            per_frame["landmarks"][spec.name] = lm
            if conf < float(args.min_conf):
                continue
            x_px = _finite_float(lm.get("x_px"))
            y_px = _finite_float(lm.get("y_px"))
            if x_px is None or y_px is None:
                continue
            xi = int(round(float(x_px)))
            yi = int(round(float(y_px)))
            color = _color_for_landmark(spec.name)
            _draw_crosshair(out, x=xi, y=yi, color_bgr=color)
            _draw_label(
                out,
                x=xi,
                y=yi,
                text=f"{spec.name} ({xi},{yi}) c={conf:.2f}",
                color_bgr=color,
            )

        out_name = f"frame_{int(frame_idx):06d}_crosshair.png"
        cv2.imwrite(str(out_dir / out_name), out)
        per_frame["output_png"] = out_name
        per_frame["written_at_ms"] = float(time.time() * 1000.0)
        _write_jsonl(frames_log, per_frame)
        exported += 1

    print(f"Output dir: {out_dir}")
    print(f"Exported:   {exported} frame(s)")
    print("Acceptance: confirm ≥3 landmarks remain correctly placed across the exported sequence.")
    return 0 if exported > 0 else 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
