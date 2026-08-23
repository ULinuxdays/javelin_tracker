"""Coordinate-space utilities for pose landmarks.

The biomechanics stack can involve multiple resolutions/spaces:
- model input size (possibly ROI-cropped/resized)
- stored landmark space (typically normalized full-frame)
- canonical space for analytics/overlays (full decoded frame pixels)

This module provides a small set of helpers to keep conversions explicit and
prevent double-scaling bugs.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence


LANDMARK_SPACE_FRAME_NORM = "frame_norm_full"
LANDMARK_SPACE_FRAME_PX = "frame_px_full"
LANDMARK_SPACE_MODEL_NORM = "model_input_norm"
LANDMARK_SPACE_MODEL_PX = "model_input_px"

CANONICAL_SPACE_FRAME_PX = LANDMARK_SPACE_FRAME_PX


def normalize_landmark_space(value: str | None) -> str | None:
    if not value:
        return None
    norm = str(value).strip().lower().replace("-", "_")
    aliases = {
        "frame_norm": LANDMARK_SPACE_FRAME_NORM,
        "frame_norm_full": LANDMARK_SPACE_FRAME_NORM,
        "framenormfull": LANDMARK_SPACE_FRAME_NORM,
        "frame_px": LANDMARK_SPACE_FRAME_PX,
        "frame_px_full": LANDMARK_SPACE_FRAME_PX,
        "framepxfull": LANDMARK_SPACE_FRAME_PX,
        "model_norm": LANDMARK_SPACE_MODEL_NORM,
        "model_input_norm": LANDMARK_SPACE_MODEL_NORM,
        "model_px": LANDMARK_SPACE_MODEL_PX,
        "model_input_px": LANDMARK_SPACE_MODEL_PX,
    }
    return aliases.get(norm, norm)


def detect_landmark_space(frames: Sequence[Any], *, sample_frames: int = 12) -> str:
    """Best-effort detection for legacy payloads that don't declare a space."""

    max_abs = 0.0
    checked = 0
    for frame in frames[: max(1, int(sample_frames))]:
        if not isinstance(frame, Mapping):
            continue
        landmarks = frame.get("landmarks")
        if not isinstance(landmarks, Sequence) or len(landmarks) != 33:
            continue
        for p in landmarks:
            if not isinstance(p, (list, tuple)) or len(p) < 2:
                continue
            try:
                x = float(p[0])
                y = float(p[1])
                c = float(p[3]) if len(p) > 3 else 1.0
            except Exception:
                continue
            if not math.isfinite(x) or not math.isfinite(y) or not math.isfinite(c):
                continue
            if c <= 0.01:
                continue
            max_abs = max(max_abs, abs(x), abs(y))
        checked += 1
        if checked >= 6:
            break

    # Normalized coords typically stay within [-0.5..1.5] with occasional excursions.
    # Pixel coords exceed 2.0 quickly on any real video.
    return LANDMARK_SPACE_FRAME_NORM if (math.isfinite(max_abs) and max_abs <= 2.0) else LANDMARK_SPACE_FRAME_PX


def landmark_xy_to_frame_px(
    x: float,
    y: float,
    *,
    full_width: int,
    full_height: int,
    landmark_space: str | None,
    geometry: Mapping[str, Any] | None = None,
) -> tuple[float, float]:
    """Convert a single landmark (x,y) into canonical full-frame pixels."""
    space = normalize_landmark_space(landmark_space) or LANDMARK_SPACE_FRAME_NORM
    fw = float(max(1, int(full_width)))
    fh = float(max(1, int(full_height)))

    if space == LANDMARK_SPACE_FRAME_PX:
        return float(x), float(y)

    if space == LANDMARK_SPACE_FRAME_NORM:
        return float(x) * fw, float(y) * fh

    if space == LANDMARK_SPACE_MODEL_NORM:
        # Model normalized coords require ROI metadata to map back to full frame pixels.
        if geometry and isinstance(geometry.get("roi_used"), (list, tuple)) and len(geometry["roi_used"]) == 4:
            rx0, ry0, rx1, ry1 = geometry["roi_used"]  # type: ignore[misc]
            try:
                x0 = float(rx0)
                y0 = float(ry0)
                x1 = float(rx1)
                y1 = float(ry1)
            except Exception:
                x0 = y0 = x1 = y1 = 0.0
            roi_w = max(1.0, x1 - x0)
            roi_h = max(1.0, y1 - y0)
            return x0 + float(x) * roi_w, y0 + float(y) * roi_h
        return float(x) * fw, float(y) * fh

    if space == LANDMARK_SPACE_MODEL_PX:
        if geometry and isinstance(geometry.get("roi_used"), (list, tuple)) and len(geometry["roi_used"]) == 4:
            rx0, ry0, rx1, ry1 = geometry["roi_used"]  # type: ignore[misc]
            try:
                x0 = float(rx0)
                y0 = float(ry0)
                x1 = float(rx1)
                y1 = float(ry1)
            except Exception:
                x0 = y0 = x1 = y1 = 0.0

            iw = geometry.get("input_width")
            ih = geometry.get("input_height")
            try:
                iw_f = float(iw) if iw is not None else None
                ih_f = float(ih) if ih is not None else None
            except Exception:
                iw_f = ih_f = None

            roi_w = max(1.0, x1 - x0)
            roi_h = max(1.0, y1 - y0)
            if iw_f and ih_f and iw_f > 0 and ih_f > 0:
                return x0 + float(x) * (roi_w / iw_f), y0 + float(y) * (roi_h / ih_f)
            return x0 + float(x), y0 + float(y)
        return float(x), float(y)

    # Unknown: fall back to a safe heuristic.
    if -0.5 <= float(x) <= 1.5 and -0.5 <= float(y) <= 1.5:
        return float(x) * fw, float(y) * fh
    return float(x), float(y)


def landmarks_to_frame_px(
    landmarks: Iterable[Iterable[object]] | None,
    *,
    full_width: int,
    full_height: int,
    landmark_space: str | None,
    geometry: Mapping[str, Any] | None = None,
) -> list[tuple[float, float, float, float]]:
    if not landmarks:
        return []
    out: list[tuple[float, float, float, float]] = []
    for item in landmarks:
        try:
            row = list(item)
        except Exception:
            out.append((0.0, 0.0, 0.0, 0.0))
            continue
        if len(row) < 2:
            out.append((0.0, 0.0, 0.0, 0.0))
            continue
        try:
            x = float(row[0])
            y = float(row[1])
            z = float(row[2]) if len(row) > 2 else 0.0
            c = float(row[3]) if len(row) > 3 else 1.0
        except Exception:
            out.append((0.0, 0.0, 0.0, 0.0))
            continue

        xf, yf = landmark_xy_to_frame_px(
            x,
            y,
            full_width=full_width,
            full_height=full_height,
            landmark_space=landmark_space,
            geometry=geometry,
        )
        out.append((float(xf), float(yf), float(z), float(c)))
    return out


__all__ = [
    "LANDMARK_SPACE_FRAME_NORM",
    "LANDMARK_SPACE_FRAME_PX",
    "LANDMARK_SPACE_MODEL_NORM",
    "LANDMARK_SPACE_MODEL_PX",
    "CANONICAL_SPACE_FRAME_PX",
    "normalize_landmark_space",
    "detect_landmark_space",
    "landmark_xy_to_frame_px",
    "landmarks_to_frame_px",
]

