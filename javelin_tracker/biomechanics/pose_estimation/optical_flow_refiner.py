"""Kinovea-style landmark refinement using optical flow.

MediaPipe pose estimation can "snap" an occluded limb (e.g., wrist behind head)
to an unrelated foreground pixel with high confidence. Kinovea mitigates this
in practice by tracking points across frames via optical flow.

This module provides an optional, lightweight refinement pass that:
- Tracks landmark 2D positions with Lucas–Kanade optical flow.
- Replaces implausible per-frame jumps with the optical-flow prediction.

IMPORTANT: Left/right swap correction is handled EXCLUSIVELY by the pipeline
(via javelin_tracker.biomechanics.utils.left_right). This module does NOT
perform any L/R swap correction to avoid double-correction bugs.

The refiner is intentionally conservative: it only intervenes when the current
pose measurement is low-confidence or far from the optical-flow prediction.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Iterable, List, Mapping, Sequence, Tuple

import cv2
import numpy as np

from javelin_tracker.biomechanics.pose_landmarks import DISTAL_JOINTS_IDX
from javelin_tracker.biomechanics.utils.left_right import DEFAULT_LR_PAIRS, apply_named_left_right_swaps, left_right_swap_decisions
from javelin_tracker.env import get_env

logger = logging.getLogger(__name__)


LandmarkTuple = Tuple[float, float, float, float]  # (x, y, z, confidence) normalized xy

_DISTAL_JOINT_SET = frozenset(int(i) for i in DISTAL_JOINTS_IDX)


@dataclass
class OpticalFlowRefineStats:
    """Simple counters to help debug refinement behavior.

    Note: The `swaps` field is deprecated and always 0. Left/right swap
    correction is now handled exclusively by the pipeline, not the refiner.
    """

    frames: int = 0
    swaps: int = 0  # Deprecated: always 0, L/R swaps handled by pipeline
    replacements: int = 0
    flow_failures: int = 0


def _as_pixel_xy(landmark: LandmarkTuple, *, width: int, height: int) -> Tuple[float, float] | None:
    x, y, _z, conf = landmark
    if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(conf)):
        return None
    if conf <= 0.0:
        return None
    # Support either normalized coords [0..1] or raw pixel coords.
    px = float(x) * float(width) if 0.0 <= float(x) <= 1.0 else float(x)
    py = float(y) * float(height) if 0.0 <= float(y) <= 1.0 else float(y)
    return (px, py)


def _to_normalized_xy(px: float, py: float, *, width: int, height: int) -> Tuple[float, float]:
    nx = float(px) / float(max(1, width))
    ny = float(py) / float(max(1, height))
    return (float(np.clip(nx, 0.0, 1.0)), float(np.clip(ny, 0.0, 1.0)))


# NOTE: _swap_landmarks and _pair_cost_px were removed as they were only used
# by the internal L/R swap correction which has been moved to the pipeline.


def correct_symmetric_swaps(
    landmarks: List[LandmarkTuple],
    previous_landmarks: List[LandmarkTuple],
    *,
    width: int,
    height: int,
    pairs: Sequence[tuple[int, int]] | None = None,
    min_improvement_px: float = 18.0,
    min_confidence: float = 0.35,
) -> int:
    """Correct left/right swaps for common symmetric landmark pairs.

    .. deprecated::
        This function is deprecated and will be removed in a future version.
        Use :func:`javelin_tracker.biomechanics.utils.left_right.left_right_swap_decisions`
        and :func:`javelin_tracker.biomechanics.utils.left_right.apply_named_left_right_swaps`
        directly instead. Left/right correction should only be performed once
        in the pipeline, not in the optical flow refiner.

    Returns:
        Number of swaps applied.
    """
    warnings.warn(
        "correct_symmetric_swaps in optical_flow_refiner is deprecated. "
        "Use javelin_tracker.biomechanics.utils.left_right functions directly. "
        "L/R correction should only be done once in the pipeline.",
        DeprecationWarning,
        stacklevel=2,
    )
    if len(landmarks) != 33 or len(previous_landmarks) != 33:
        return 0

    # Prefer the named, javelin-relevant set by default, but allow callers to override.
    use_pairs: Mapping[str, tuple[int, int]]
    if pairs is None:
        use_pairs = DEFAULT_LR_PAIRS
    else:
        use_pairs = {f"pair_{i}": (int(a), int(b)) for i, (a, b) in enumerate(pairs)}

    decisions = left_right_swap_decisions(
        landmarks,
        previous_landmarks,
        width=int(width),
        height=int(height),
        pairs=use_pairs,
        min_improvement_px=float(min_improvement_px),
        min_confidence=float(min_confidence),
        include_details=False,
    )
    to_swap = decisions.get("swaps") if isinstance(decisions, dict) else None
    if not isinstance(to_swap, list) or not to_swap:
        return 0
    return int(apply_named_left_right_swaps(landmarks, pairs_to_swap=[str(n) for n in to_swap], pairs=use_pairs))


class OpticalFlowLandmarkRefiner:
    """Refine landmark trajectories using per-frame optical flow."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        confidence_threshold: float = 0.5,
        replace_distance_fraction: float = 0.08,
        max_flow_error: float = 25.0,
        max_points: int = 33,
    ) -> None:
        self.enabled = bool(enabled)
        self.confidence_threshold = float(confidence_threshold)
        self.replace_distance_fraction = float(replace_distance_fraction)
        self.max_flow_error = float(max_flow_error)
        self.max_points = int(max_points)

        self._prev_gray: np.ndarray | None = None
        self._prev_landmarks: List[LandmarkTuple] | None = None
        self.stats = OpticalFlowRefineStats()

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_landmarks = None
        self.stats = OpticalFlowRefineStats()

    def update_landmarks(self, landmarks: List[LandmarkTuple]) -> None:
        """Update the internal previous landmarks state.

        Call this method after making external modifications to landmarks
        (e.g., L/R swap correction in the pipeline) to keep the refiner's
        internal state synchronized with the pipeline's state.

        This ensures that the next frame's optical flow tracking uses the
        correct (post-modification) landmarks as the reference point.

        Args:
            landmarks: The final landmarks after all pipeline modifications.
                      Must be length 33. If not, the update is silently ignored.
        """
        if not isinstance(landmarks, list) or len(landmarks) != 33:
            logger.warning(
                "update_landmarks called with invalid landmarks (len=%s), ignoring",
                len(landmarks) if isinstance(landmarks, list) else "N/A",
            )
            return
        # Deep copy to avoid external mutation affecting internal state
        self._prev_landmarks = [
            (float(lm[0]), float(lm[1]), float(lm[2]), float(lm[3]))
            for lm in landmarks
        ]

    def get_prev_landmarks(self) -> List[LandmarkTuple] | None:
        """Return a copy of the current internal previous landmarks state.

        Returns None if no previous landmarks are stored (first frame or after reset).
        """
        if self._prev_landmarks is None:
            return None
        return list(self._prev_landmarks)

    def _replace_threshold_px(self, width: int, height: int) -> float:
        return float(max(8.0, self.replace_distance_fraction * float(min(width, height))))

    @staticmethod
    def _high_conf_replace_multiplier(idx: int) -> float:
        raw = get_env("POSE_OPTICAL_FLOW_HIGH_CONF_MULTIPLIER")
        if raw:
            try:
                return float(max(1.0, float(raw)))
            except Exception:
                pass
        # More aggressive for distal joints that commonly snap under occlusion.
        if int(idx) in _DISTAL_JOINT_SET:
            return 1.75
        return 2.25

    def refine(
        self,
        frame_bgr: np.ndarray,
        landmarks: List[LandmarkTuple],
        *,
        person_bbox: tuple[int, int, int, int] | None = None,
    ) -> List[LandmarkTuple]:
        """Return refined landmarks for the given frame.

        The returned list is always length 33. The input list is not mutated.
        """
        if not self.enabled:
            return landmarks
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            return landmarks
        if len(landmarks) != 33:
            return landmarks

        height, width = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        if height <= 2 or width <= 2:
            return landmarks

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        current = list(landmarks)
        self.stats.frames += 1

        gate_bbox: tuple[float, float, float, float] | None = None
        if person_bbox is not None:
            try:
                x0, y0, x1, y1 = (float(person_bbox[0]), float(person_bbox[1]), float(person_bbox[2]), float(person_bbox[3]))
            except Exception:
                x0 = y0 = x1 = y1 = 0.0
            if x1 > x0 + 2 and y1 > y0 + 2:
                pad = 0.12
                pad_x = (x1 - x0) * pad
                pad_y = (y1 - y0) * pad
                gx0 = max(-10.0, x0 - pad_x)
                gy0 = max(-10.0, y0 - pad_y)
                gx1 = min(float(width) + 10.0, x1 + pad_x)
                gy1 = min(float(height) + 10.0, y1 + pad_y)
                gate_bbox = (gx0, gy0, gx1, gy1)

        if self._prev_gray is None or self._prev_landmarks is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            self._prev_landmarks = current
            return current

        # NOTE: Left/right swap correction is handled EXCLUSIVELY by the pipeline
        # (javelin_tracker.biomechanics.pose_estimation.pipeline). We do NOT perform
        # any L/R swap correction here to avoid double-correction bugs that cause
        # markers to link to false points.
        #
        # The optical flow refiner only handles:
        # - Tracking landmarks via Lucas-Kanade optical flow
        # - Replacing low-confidence/implausible jumps with flow predictions

        # Track previous landmarks forward with optical flow.
        prev_points: list[tuple[float, float]] = []
        indices: list[int] = []
        for idx, lm in enumerate(self._prev_landmarks[: self.max_points]):
            xy = _as_pixel_xy(lm, width=width, height=height)
            if xy is None:
                continue
            prev_points.append(xy)
            indices.append(idx)

        if not prev_points:
            self.stats.flow_failures += 1
            logger.debug("Optical flow: no valid previous points, skipping refinement")
            self._prev_gray = gray
            self._prev_landmarks = current
            return current

        prev_pts = np.array(prev_points, dtype=np.float32).reshape(-1, 1, 2)

        # Lucas-Kanade parameters - tuned for pose landmark tracking
        lk_params = dict(
            winSize=(31, 31),  # Slightly smaller window for better precision
            maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

        # Forward tracking: prev frame -> current frame
        next_pts, status_fwd, errors_fwd = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            gray,
            prev_pts,
            None,
            **lk_params,
        )

        if next_pts is None or status_fwd is None:
            self.stats.flow_failures += 1
            logger.debug("Optical flow: forward tracking failed, skipping refinement")
            self._prev_gray = gray
            self._prev_landmarks = current
            return current

        # BIDIRECTIONAL VALIDATION: Track back from current to prev frame
        # This catches drift and ensures the optical flow is reliable
        # Based on OpenCV's official lk_track.py sample
        back_pts, status_bwd, _ = cv2.calcOpticalFlowPyrLK(
            gray,
            self._prev_gray,
            next_pts,
            None,
            **lk_params,
        )

        if back_pts is None or status_bwd is None:
            self.stats.flow_failures += 1
            logger.debug("Optical flow: backward validation failed, skipping refinement")
            self._prev_gray = gray
            self._prev_landmarks = current
            return current

        # Calculate forward-backward error for each point
        # Only trust points where backward tracking returns close to original
        fb_error = np.abs(prev_pts - back_pts).reshape(-1, 2).max(axis=1)
        fb_error_threshold = 2.0  # Max 2 pixels forward-backward error

        # Combined validity: forward tracking OK AND backward validation OK
        status_fwd = status_fwd.reshape(-1)
        status_bwd = status_bwd.reshape(-1)
        valid_flow = (status_fwd == 1) & (status_bwd == 1) & (fb_error < fb_error_threshold)

        replace_threshold_px = self._replace_threshold_px(width, height)
        conf_thresh = float(self.confidence_threshold)

        # Track how many flow predictions we trust vs reject
        trusted_flows = 0
        rejected_flows = 0

        for j, idx in enumerate(indices):
            # Skip if bidirectional validation failed
            if not valid_flow[j]:
                rejected_flows += 1
                continue

            trusted_flows += 1

            pred_px = float(next_pts[j, 0, 0])
            pred_py = float(next_pts[j, 0, 1])
            if not (np.isfinite(pred_px) and np.isfinite(pred_py)):
                continue
            if pred_px < -5 or pred_px > width + 5 or pred_py < -5 or pred_py > height + 5:
                continue
            if gate_bbox is not None:
                gx0, gy0, gx1, gy1 = gate_bbox
                if not (gx0 <= pred_px <= gx1 and gy0 <= pred_py <= gy1):
                    continue

            pose_x, pose_y, pose_z, pose_c = current[idx]
            pose_xy = _as_pixel_xy((pose_x, pose_y, pose_z, pose_c), width=width, height=height)
            prev_z = float(self._prev_landmarks[idx][2])
            prev_c = float(self._prev_landmarks[idx][3])

            # CONSERVATIVE REPLACEMENT LOGIC:
            # Prefer MediaPipe's pose detection over optical flow predictions.
            # Only replace when pose detection is clearly bad or missing.
            should_replace = False

            if pose_xy is None:
                # No valid pose measurement at all - use flow prediction
                should_replace = True
            elif gate_bbox is not None:
                gx0, gy0, gx1, gy1 = gate_bbox
                if not (gx0 <= float(pose_xy[0]) <= gx1 and gy0 <= float(pose_xy[1]) <= gy1):
                    # Pose is outside the expected athlete region - likely wrong
                    should_replace = True
            elif float(pose_c) < 0.15:
                # Very low confidence (< 15%) - pose detection failed
                should_replace = True
            elif float(pose_c) < conf_thresh:
                # Low-medium confidence - check if flow prediction is much better
                dx = float(pose_xy[0]) - pred_px
                dy = float(pose_xy[1]) - pred_py
                dist = float(np.hypot(dx, dy))
                # Only replace if pose is FAR from flow prediction (suggests pose snapped wrong)
                # Use a larger threshold to avoid replacing good-enough poses
                should_replace = dist > (replace_threshold_px * 2.5)
            else:
                # Good confidence - trust the pose detection
                # Only replace if wildly inconsistent (suggests occlusion snap)
                dx = float(pose_xy[0]) - pred_px
                dy = float(pose_xy[1]) - pred_py
                dist = float(np.hypot(dx, dy))
                if float(pose_c) >= 0.85:
                    # High confidence - almost never replace
                    should_replace = dist > (replace_threshold_px * 4.0)
                elif float(pose_c) >= 0.65:
                    # Medium-high confidence - rarely replace
                    should_replace = dist > (replace_threshold_px * 3.0)
                else:
                    # Medium confidence - sometimes replace if very far
                    should_replace = dist > (replace_threshold_px * 2.0)

            if not should_replace:
                continue

            nx, ny = _to_normalized_xy(pred_px, pred_py, width=width, height=height)
            use_z = float(pose_z) if np.isfinite(pose_z) and float(pose_c) >= 0.1 else prev_z
            # Mark as "usable but not perfect": slightly above the validity threshold.
            fallback_conf = max(conf_thresh + 0.05, min(0.85, max(float(pose_c), prev_c * 0.85)))
            current[idx] = (float(nx), float(ny), float(use_z), float(fallback_conf))
            self.stats.replacements += 1
            logger.debug(
                "Optical flow: replaced landmark %s (conf=%.2f) with flow prediction",
                idx, pose_c,
            )

        # Log summary for this frame
        if trusted_flows > 0 or rejected_flows > 0:
            logger.debug(
                "Optical flow: %d/%d points passed bidirectional validation, %d replacements",
                trusted_flows, trusted_flows + rejected_flows, self.stats.replacements,
            )

        # CRITICAL: Always update state with the CURRENT frame's data
        # This ensures we track frame-by-frame, not stuck on first frame
        self._prev_gray = gray
        self._prev_landmarks = current  # Updated landmarks (with any replacements)
        return current


def iter_refined_landmarks(
    frames_bgr: Iterable[np.ndarray],
    landmarks_per_frame: Iterable[List[LandmarkTuple]],
    *,
    enabled: bool = True,
    confidence_threshold: float = 0.5,
) -> Tuple[List[List[LandmarkTuple]], OpticalFlowRefineStats]:
    """Convenience helper to refine an entire sequence (used by tests)."""
    refiner = OpticalFlowLandmarkRefiner(
        enabled=enabled,
        confidence_threshold=confidence_threshold,
    )
    refined: List[List[LandmarkTuple]] = []
    for frame, landmarks in zip(frames_bgr, landmarks_per_frame):
        refined.append(refiner.refine(frame, landmarks))
    return refined, refiner.stats
