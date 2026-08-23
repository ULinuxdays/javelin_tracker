"""Left/right sanity checks for pose landmarks.

These checks are designed to catch a common failure mode in pose estimation:
left/right identity confusion, where "left_*" landmarks suddenly attach to the
right limb (and vice-versa).

The strategy is intentionally conservative:
- Use a continuity-based cost: compare (L->prevL, R->prevR) vs (L->prevR, R->prevL).
- Only recommend auto-swaps when confidence is sufficiently high and the
  continuity improvement is meaningful (to avoid flapping).
- When the continuity improvement suggests a swap but confidence is low,
  mark the pair as "uncertain" (do not auto-fix).

IMPORTANT: This module is the ONLY place where L/R swap correction should occur.
The optical flow refiner does NOT perform any L/R swaps to avoid double-correction.
"""

from __future__ import annotations

import logging
import math
from typing import Mapping, Sequence, Tuple

import numpy as np

from javelin_tracker.biomechanics.pose_landmarks import JAVELIN_JOINT_PAIRS

logger = logging.getLogger(__name__)

LandmarkTuple = Tuple[float, float, float, float]  # (x, y, z, confidence)


DEFAULT_LR_PAIRS: Mapping[str, tuple[int, int]] = {
    name: pair.indices for name, pair in JAVELIN_JOINT_PAIRS.items()
}


def _finite_float(value: object) -> float | None:
    try:
        num = float(value)  # type: ignore[arg-type]
    except Exception:
        return None
    return num if math.isfinite(num) else None


def _as_pixel_xy(
    landmark: LandmarkTuple,
    *,
    width: int,
    height: int,
) -> tuple[float, float] | None:
    x, y, _z, conf = landmark
    if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(conf)):
        return None
    if float(conf) <= 0.0:
        return None
    w = int(max(1, width))
    h = int(max(1, height))
    px = float(x) * float(w) if 0.0 <= float(x) <= 1.0 else float(x)
    py = float(y) * float(h) if 0.0 <= float(y) <= 1.0 else float(y)
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    return (px, py)


def _pair_costs_px(
    current: Sequence[LandmarkTuple],
    previous: Sequence[LandmarkTuple],
    *,
    idx_left: int,
    idx_right: int,
    width: int,
    height: int,
) -> tuple[float, float] | None:
    if len(current) != 33 or len(previous) != 33:
        return None
    if not (0 <= int(idx_left) < 33 and 0 <= int(idx_right) < 33):
        return None

    cur_l = _as_pixel_xy(current[int(idx_left)], width=width, height=height)
    cur_r = _as_pixel_xy(current[int(idx_right)], width=width, height=height)
    prev_l = _as_pixel_xy(previous[int(idx_left)], width=width, height=height)
    prev_r = _as_pixel_xy(previous[int(idx_right)], width=width, height=height)
    if cur_l is None or cur_r is None or prev_l is None or prev_r is None:
        return None

    cur_l = np.asarray(cur_l, dtype=float)
    cur_r = np.asarray(cur_r, dtype=float)
    prev_l = np.asarray(prev_l, dtype=float)
    prev_r = np.asarray(prev_r, dtype=float)

    no_swap = float(np.linalg.norm(cur_l - prev_l) + np.linalg.norm(cur_r - prev_r))
    swapped = float(np.linalg.norm(cur_l - prev_r) + np.linalg.norm(cur_r - prev_l))
    return (no_swap, swapped)


def _pair_min_confidence(
    current: Sequence[LandmarkTuple],
    previous: Sequence[LandmarkTuple],
    *,
    idx_left: int,
    idx_right: int,
) -> float | None:
    if len(current) != 33 or len(previous) != 33:
        return None
    try:
        cl = _finite_float(current[int(idx_left)][3])
        cr = _finite_float(current[int(idx_right)][3])
        pl = _finite_float(previous[int(idx_left)][3])
        pr = _finite_float(previous[int(idx_right)][3])
    except Exception:
        return None
    vals = [v for v in (cl, cr, pl, pr) if v is not None]
    if len(vals) != 4:
        return None
    return float(min(vals))


def expected_left_lt_right_relation(*, mirrored_display: bool) -> str:
    """Return expected x-order relation for left vs right in display space.

    NOTE: This is only meaningful when the camera viewpoint is consistent
    (e.g., a standard behind-the-athlete view). For other viewpoints, use
    stability/continuity checks instead.
    """

    return ">" if bool(mirrored_display) else "<"


def left_right_order_relation(
    landmarks: Sequence[LandmarkTuple],
    *,
    idx_left: int,
    idx_right: int,
    width: int,
    height: int,
    min_confidence: float = 0.35,
) -> str | None:
    """Return '<' if left_x < right_x, '>' if left_x > right_x, else None."""
    if len(landmarks) != 33:
        return None
    if not (0 <= int(idx_left) < 33 and 0 <= int(idx_right) < 33):
        return None
    left_landmark = landmarks[int(idx_left)]
    right_landmark = landmarks[int(idx_right)]
    cl = _finite_float(left_landmark[3]) or 0.0
    cr = _finite_float(right_landmark[3]) or 0.0
    if float(cl) < float(min_confidence) or float(cr) < float(min_confidence):
        return None
    pl = _as_pixel_xy(left_landmark, width=width, height=height)
    pr = _as_pixel_xy(right_landmark, width=width, height=height)
    if pl is None or pr is None:
        return None
    if float(pl[0]) == float(pr[0]):
        return None
    return "<" if float(pl[0]) < float(pr[0]) else ">"


def left_right_swap_decisions(
    current: Sequence[LandmarkTuple],
    previous: Sequence[LandmarkTuple],
    *,
    width: int,
    height: int,
    pairs: Mapping[str, tuple[int, int]] | None = None,
    min_improvement_px: float = 18.0,
    min_confidence: float = 0.35,
    include_details: bool = False,
) -> dict[str, object]:
    """Detect likely left/right swaps via temporal continuity.

    This is the canonical function for L/R swap detection. It should be called
    ONCE per frame in the pipeline. Do not call from multiple places to avoid
    double-correction bugs.

    Args:
        current: Current frame landmarks (must be length 33).
        previous: Previous frame landmarks (must be length 33).
        width: Frame width in pixels.
        height: Frame height in pixels.
        pairs: Optional mapping of pair names to (left_idx, right_idx) tuples.
        min_improvement_px: Minimum pixel improvement to trigger a swap.
        min_confidence: Minimum landmark confidence to allow auto-correction.
        include_details: If True, include per-pair cost metadata in output.

    Returns:
        Dict with:
          - swaps: list[str] (pair names recommended to swap)
          - uncertain: list[str] (swap would improve continuity but confidence too low)
          - details: optional per-pair cost metadata (when include_details=True)
    """
    # Input validation
    if not isinstance(current, (list, tuple)) or len(current) != 33:
        logger.debug("left_right_swap_decisions: invalid current landmarks (len=%s)",
                     len(current) if isinstance(current, (list, tuple)) else "N/A")
        return {"swaps": [], "uncertain": []}
    if not isinstance(previous, (list, tuple)) or len(previous) != 33:
        logger.debug("left_right_swap_decisions: invalid previous landmarks (len=%s)",
                     len(previous) if isinstance(previous, (list, tuple)) else "N/A")
        return {"swaps": [], "uncertain": []}
    if width <= 0 or height <= 0:
        logger.debug("left_right_swap_decisions: invalid dimensions (%sx%s)", width, height)
        return {"swaps": [], "uncertain": []}

    use_pairs = pairs or DEFAULT_LR_PAIRS
    swaps: list[str] = []
    uncertain: list[str] = []
    details: dict[str, object] | None = {} if include_details else None

    # Validate thresholds
    thr = float(max(0.0, min_improvement_px))
    min_c = float(max(0.0, min(1.0, min_confidence)))

    for name, (idx_l, idx_r) in use_pairs.items():
        costs = _pair_costs_px(current, previous, idx_left=int(idx_l), idx_right=int(idx_r), width=width, height=height)
        if costs is None:
            continue
        no_swap, swapped = costs
        improvement = float(no_swap - swapped)
        if not math.isfinite(improvement):
            continue
        if improvement <= thr:
            if details is not None:
                details[name] = {
                    "left_index": int(idx_l),
                    "right_index": int(idx_r),
                    "no_swap_cost_px": float(no_swap),
                    "swap_cost_px": float(swapped),
                    "improvement_px": float(improvement),
                    "action": "none",
                }
            continue

        cmin = _pair_min_confidence(current, previous, idx_left=int(idx_l), idx_right=int(idx_r))
        action = "uncertain"
        if cmin is not None and float(cmin) >= min_c:
            action = "swap"
            swaps.append(str(name))
        else:
            uncertain.append(str(name))

        if details is not None:
            details[name] = {
                "left_index": int(idx_l),
                "right_index": int(idx_r),
                "no_swap_cost_px": float(no_swap),
                "swap_cost_px": float(swapped),
                "improvement_px": float(improvement),
                "min_confidence_observed": float(cmin) if cmin is not None else None,
                "min_confidence_required": float(min_c),
                "action": action,
            }

    out: dict[str, object] = {"swaps": swaps, "uncertain": uncertain}
    if details is not None:
        out["details"] = details
    return out


def apply_named_left_right_swaps(
    landmarks: list[LandmarkTuple],
    *,
    pairs_to_swap: Sequence[str],
    pairs: Mapping[str, tuple[int, int]] | None = None,
) -> int:
    """Swap the specified named pairs in-place; returns number of swaps applied.

    This function modifies the landmarks list IN-PLACE. After calling this,
    you should synchronize any other systems that track landmark state
    (e.g., call OpticalFlowLandmarkRefiner.update_landmarks()).

    Args:
        landmarks: Mutable list of landmarks (length 33). Modified in-place.
        pairs_to_swap: Names of pairs to swap (e.g., ["shoulders", "wrists"]).
        pairs: Optional mapping of pair names to (left_idx, right_idx) tuples.

    Returns:
        Number of swaps actually applied.
    """
    # Input validation
    if not isinstance(landmarks, list):
        logger.warning("apply_named_left_right_swaps: landmarks must be a list, got %s",
                       type(landmarks).__name__)
        return 0
    if len(landmarks) != 33:
        logger.warning("apply_named_left_right_swaps: landmarks must have length 33, got %s",
                       len(landmarks))
        return 0
    if not pairs_to_swap:
        return 0

    use_pairs = pairs or DEFAULT_LR_PAIRS
    applied = 0
    for name in pairs_to_swap:
        if name not in use_pairs:
            logger.debug("apply_named_left_right_swaps: unknown pair name '%s'", name)
            continue
        a, b = use_pairs[name]
        # Guard against same index (would be a no-op but indicates a bug)
        if a == b:
            logger.warning("apply_named_left_right_swaps: pair '%s' has same indices (%s, %s)",
                           name, a, b)
            continue
        if not (0 <= int(a) < len(landmarks) and 0 <= int(b) < len(landmarks)):
            logger.warning("apply_named_left_right_swaps: pair '%s' has invalid indices (%s, %s)",
                           name, a, b)
            continue
        landmarks[int(a)], landmarks[int(b)] = landmarks[int(b)], landmarks[int(a)]
        applied += 1
        logger.debug("apply_named_left_right_swaps: swapped pair '%s' (indices %s <-> %s)",
                     name, a, b)
    return int(applied)


__all__ = [
    "LandmarkTuple",
    "DEFAULT_LR_PAIRS",
    "expected_left_lt_right_relation",
    "left_right_order_relation",
    "left_right_swap_decisions",
    "apply_named_left_right_swaps",
]
