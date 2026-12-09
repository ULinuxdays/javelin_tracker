"""End-to-end pose extraction pipeline for javelin biomechanics."""

from __future__ import annotations

import json
import math
import signal
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from rich.progress import Progress

from javelin_tracker.biomechanics.config import (
    BIOMECHANICS_LOGGER as logger,
    CONFIDENCE_THRESHOLD,
    FRAME_SMOOTHING_WINDOW,
    VALID_FRAME_THRESHOLD,
)
from javelin_tracker.biomechanics.pose_estimation.pose_detector import (
    PoseDetector,
    landmarks_collapse_to_corner,
)
from javelin_tracker.biomechanics.pose_estimation.optical_flow_refiner import OpticalFlowLandmarkRefiner
from javelin_tracker.biomechanics.pose_estimation.calibrated_postprocessor import (
    CalibratedPostProcessor,
    init_calibration,
)
from javelin_tracker.biomechanics.pose_estimation.phase_aware_enforcer import (
    PhaseAwareEnforcer,
    create_phase_enforcer,
)
from javelin_tracker.biomechanics.pose_estimation.phase_specific_model import init_phase_model
from javelin_tracker.biomechanics.pose_landmarks import JAVELIN_JOINT_PAIRS, POSE_LANDMARKS
from javelin_tracker.biomechanics.utils.coordinates import (
    CANONICAL_SPACE_FRAME_PX,
    detect_landmark_space,
    landmark_xy_to_frame_px,
)
from javelin_tracker.biomechanics.utils.filtering import (
    bone_length_outlier_mask,
    fill_low_confidence_landmarks,
    joint_displacement_outlier_mask,
    kalman_smooth_landmarks,
    one_euro_smooth_landmarks,
    smooth_landmarks,
    smoothing_quality_report,
)
from javelin_tracker.biomechanics.utils.left_right import (
    DEFAULT_LR_PAIRS,
    apply_named_left_right_swaps,
    expected_left_lt_right_relation,
    left_right_swap_decisions,
)
from javelin_tracker.biomechanics.utils.video import extract_frames, get_video_metadata, validate_video_readable
from javelin_tracker.env import get_env


KEY_JOINTS: dict[str, int] = {
    "left_shoulder": POSE_LANDMARKS["left_shoulder"],
    "right_shoulder": POSE_LANDMARKS["right_shoulder"],
    "left_elbow": POSE_LANDMARKS["left_elbow"],
    "right_elbow": POSE_LANDMARKS["right_elbow"],
    "left_wrist": POSE_LANDMARKS["left_wrist"],
    "right_wrist": POSE_LANDMARKS["right_wrist"],
    "left_hip": POSE_LANDMARKS["left_hip"],
    "right_hip": POSE_LANDMARKS["right_hip"],
    "left_knee": POSE_LANDMARKS["left_knee"],
    "right_knee": POSE_LANDMARKS["right_knee"],
    "left_ankle": POSE_LANDMARKS["left_ankle"],
    "right_ankle": POSE_LANDMARKS["right_ankle"],
}

TORSO_JOINTS = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
ARM_JOINTS = ("left_elbow", "right_elbow", "left_wrist", "right_wrist")
LEG_JOINTS = ("left_knee", "right_knee", "left_ankle", "right_ankle")

# Common bone pairs for outlier detection/smoothing (indices derived from mapping).
ARM_BONES: tuple[tuple[int, int], ...] = (
    (POSE_LANDMARKS["left_shoulder"], POSE_LANDMARKS["left_elbow"]),
    (POSE_LANDMARKS["left_elbow"], POSE_LANDMARKS["left_wrist"]),
    (POSE_LANDMARKS["right_shoulder"], POSE_LANDMARKS["right_elbow"]),
    (POSE_LANDMARKS["right_elbow"], POSE_LANDMARKS["right_wrist"]),
)
LEG_BONES: tuple[tuple[int, int], ...] = (
    (POSE_LANDMARKS["left_hip"], POSE_LANDMARKS["left_knee"]),
    (POSE_LANDMARKS["left_knee"], POSE_LANDMARKS["left_ankle"]),
    (POSE_LANDMARKS["right_hip"], POSE_LANDMARKS["right_knee"]),
    (POSE_LANDMARKS["right_knee"], POSE_LANDMARKS["right_ankle"]),
)
OUTLIER_JOINT_INDICES: tuple[int, ...] = (
    POSE_LANDMARKS["left_elbow"],
    POSE_LANDMARKS["right_elbow"],
    POSE_LANDMARKS["left_wrist"],
    POSE_LANDMARKS["right_wrist"],
    POSE_LANDMARKS["left_knee"],
    POSE_LANDMARKS["right_knee"],
    POSE_LANDMARKS["left_ankle"],
    POSE_LANDMARKS["right_ankle"],
)


def _finite_float(value: object) -> float | None:
    try:
        num = float(value)  # type: ignore[arg-type]
    except Exception:
        return None
    return num if math.isfinite(num) else None


def _frame_timestamp_ms(frame_record: dict[str, Any], *, fps: float) -> float | None:
    ts = _finite_float(frame_record.get("timestamp_ms"))
    if ts is not None:
        return ts
    idx = frame_record.get("frame_idx")
    try:
        idx_i = int(idx)
    except Exception:
        return None
    if fps <= 0:
        return None
    return float(idx_i) * (1000.0 / float(fps))


def _cluster_ranges(
    frames: list[dict[str, Any]],
    *,
    predicate: Callable[[dict[str, Any]], bool],
) -> list[dict[str, int]]:
    clusters: list[dict[str, int]] = []
    start_pos: int | None = None
    start_frame: int | None = None
    prev_pos: int | None = None
    prev_frame: int | None = None

    for i, frame in enumerate(frames):
        idx_raw = frame.get("frame_idx")
        try:
            idx = int(idx_raw)
        except Exception:
            idx = int(i)

        active = bool(predicate(frame))
        if active:
            if start_pos is None:
                start_pos = int(i)
                start_frame = int(idx)
                prev_pos = int(i)
                prev_frame = int(idx)
            elif prev_frame is not None and idx == prev_frame + 1:
                prev_pos = int(i)
                prev_frame = int(idx)
            else:
                clusters.append(
                    {
                        "start_pos": int(start_pos),
                        "end_pos": int(prev_pos if prev_pos is not None else start_pos),
                        "start_frame": int(start_frame if start_frame is not None else idx),
                        "end_frame": int(prev_frame if prev_frame is not None else idx),
                    }
                )
                start_pos = int(i)
                start_frame = int(idx)
                prev_pos = int(i)
                prev_frame = int(idx)
        else:
            if start_pos is not None:
                clusters.append(
                    {
                        "start_pos": int(start_pos),
                        "end_pos": int(prev_pos if prev_pos is not None else start_pos),
                        "start_frame": int(start_frame if start_frame is not None else idx),
                        "end_frame": int(prev_frame if prev_frame is not None else idx),
                    }
                )
                start_pos = None
                start_frame = None
                prev_pos = None
                prev_frame = None

    if start_pos is not None:
        clusters.append(
            {
                "start_pos": int(start_pos),
                "end_pos": int(prev_pos if prev_pos is not None else start_pos),
                "start_frame": int(start_frame if start_frame is not None else start_pos),
                "end_frame": int(prev_frame if prev_frame is not None else start_frame if start_frame is not None else start_pos),
            }
        )
    return clusters


def _confidence_summary(
    conf_row: np.ndarray | None,
    *,
    confidence_threshold: float,
    min_present_conf: float,
) -> dict[str, float | None]:
    if conf_row is None or not isinstance(conf_row, np.ndarray) or conf_row.size == 0:
        return {
            "min": None,
            "mean": None,
            "max": None,
            "present_ratio": None,
            "above_threshold_ratio": None,
        }
    conf = np.asarray(conf_row, dtype=float).reshape(-1)
    finite = np.isfinite(conf)
    if not bool(np.any(finite)):
        return {
            "min": None,
            "mean": None,
            "max": None,
            "present_ratio": 0.0,
            "above_threshold_ratio": 0.0,
        }
    conf_f = conf[finite]
    present_ratio = float(np.mean(conf_f >= float(min_present_conf))) if conf_f.size else 0.0
    above_ratio = float(np.mean(conf_f >= float(confidence_threshold))) if conf_f.size else 0.0
    return {
        "min": float(np.min(conf_f)) if conf_f.size else None,
        "mean": float(np.mean(conf_f)) if conf_f.size else None,
        "max": float(np.max(conf_f)) if conf_f.size else None,
        "present_ratio": present_ratio,
        "above_threshold_ratio": above_ratio,
    }


def _key_joint_confidences(
    conf_row: np.ndarray | None,
    *,
    include_full: bool = False,
) -> dict[str, float | None] | list[float | None]:
    if conf_row is None or not isinstance(conf_row, np.ndarray) or conf_row.size == 0:
        return {} if not include_full else []
    conf = np.asarray(conf_row, dtype=float).reshape(-1)
    if include_full:
        return [(_finite_float(v) or 0.0) if _finite_float(v) is not None else 0.0 for v in conf.tolist()]
    out: dict[str, float | None] = {}
    for name, idx in KEY_JOINTS.items():
        if idx < 0 or idx >= int(conf.size):
            out[name] = None
        else:
            out[name] = _finite_float(conf[idx])
    return out


def _bone_length_invariants_report(
    frames: list[dict[str, Any]],
    *,
    metadata: dict[str, Any],
    landmark_space: str,
    min_confidence: float = 0.35,
    min_present_conf: float = 0.01,
    rel_dev_threshold: float = 0.25,
    min_flagged_frames: int = 5,
) -> dict[str, Any]:
    """Validate approximate segment-length invariants in full-frame pixel space.

    This is an engineering diagnostic, not a claim of perfect physical constancy.
    Pixel-space lengths change with perspective/foreshortening, but large oscillations
    or sharp spikes often indicate coordinate-space errors or landmark swaps.
    """

    full_w = _finite_float(metadata.get("width"))
    full_h = _finite_float(metadata.get("height"))
    if full_w is None or full_h is None or full_w <= 0 or full_h <= 0:
        return {
            "unit": "unknown",
            "landmark_space": str(landmark_space),
            "error": "Missing video width/height; cannot compute pixel-space segment lengths.",
            "segments": [],
        }

    fw = int(round(full_w))
    fh = int(round(full_h))
    fps = float(metadata.get("fps") or 30.0)

    seg_defs: list[dict[str, object]] = [
        {"name": "upper_arm_left", "a": "left_shoulder", "b": "left_elbow"},
        {"name": "forearm_left", "a": "left_elbow", "b": "left_wrist"},
        {"name": "upper_arm_right", "a": "right_shoulder", "b": "right_elbow"},
        {"name": "forearm_right", "a": "right_elbow", "b": "right_wrist"},
        {"name": "thigh_left", "a": "left_hip", "b": "left_knee"},
        {"name": "shank_left", "a": "left_knee", "b": "left_ankle"},
        {"name": "thigh_right", "a": "right_hip", "b": "right_knee"},
        {"name": "shank_right", "a": "right_knee", "b": "right_ankle"},
        {"name": "torso_left", "a": "left_shoulder", "b": "left_hip"},
        {"name": "torso_right", "a": "right_shoulder", "b": "right_hip"},
        {"name": "shoulder_width", "a": "left_shoulder", "b": "right_shoulder"},
        {"name": "hip_width", "a": "left_hip", "b": "right_hip"},
    ]

    min_conf = float(min_confidence)
    present_conf = float(min_present_conf)
    rel_thr = float(rel_dev_threshold)
    min_bad = int(max(1, min_flagged_frames))

    def _cluster_by_adjacency(frame_ids: list[int], mask: np.ndarray) -> list[dict[str, int]]:
        # Cluster consecutive flagged samples (in the processed sequence).
        clusters: list[dict[str, int]] = []
        start = None
        prev_idx = None
        for i, fid in enumerate(frame_ids):
            if not bool(mask[i]):
                if start is not None and prev_idx is not None:
                    clusters.append(
                        {
                            "start_frame": int(frame_ids[start]),
                            "end_frame": int(frame_ids[prev_idx]),
                            "n_samples": int(prev_idx - start + 1),
                        }
                    )
                start = None
                prev_idx = None
                continue
            if start is None:
                start = int(i)
                prev_idx = int(i)
                continue
            prev_idx = int(i)
        if start is not None and prev_idx is not None:
            clusters.append(
                {
                    "start_frame": int(frame_ids[start]),
                    "end_frame": int(frame_ids[prev_idx]),
                    "n_samples": int(prev_idx - start + 1),
                }
            )
        return clusters

    segments: list[dict[str, object]] = []
    for seg in seg_defs:
        name = str(seg["name"])
        a_name = str(seg["a"])
        b_name = str(seg["b"])
        a_idx = int(POSE_LANDMARKS[a_name])
        b_idx = int(POSE_LANDMARKS[b_name])

        frame_ids: list[int] = []
        times_s: list[float] = []
        lengths_px: list[float] = []
        strict: list[bool] = []

        for i, fr in enumerate(frames):
            if not isinstance(fr, dict):
                continue
            lms = fr.get("landmarks")
            if not isinstance(lms, list) or len(lms) != 33:
                continue
            try:
                ax, ay, _az, ac = lms[a_idx]
                bx, by, _bz, bc = lms[b_idx]
            except Exception:
                continue

            axf = _finite_float(ax)
            ayf = _finite_float(ay)
            bxf = _finite_float(bx)
            byf = _finite_float(by)
            acf = _finite_float(ac) or 0.0
            bcf = _finite_float(bc) or 0.0
            if axf is None or ayf is None or bxf is None or byf is None:
                continue
            if acf < present_conf or bcf < present_conf:
                continue

            geom = fr.get("geometry") if isinstance(fr.get("geometry"), dict) else None
            xa_px, ya_px = landmark_xy_to_frame_px(
                axf,
                ayf,
                full_width=fw,
                full_height=fh,
                landmark_space=landmark_space,
                geometry=geom,
            )
            xb_px, yb_px = landmark_xy_to_frame_px(
                bxf,
                byf,
                full_width=fw,
                full_height=fh,
                landmark_space=landmark_space,
                geometry=geom,
            )
            d = float(math.hypot(xa_px - xb_px, ya_px - yb_px))
            if not math.isfinite(d) or d <= 0:
                continue

            fid_raw = fr.get("frame_idx")
            try:
                fid = int(fid_raw)
            except Exception:
                fid = int(i)
            ts_ms = _frame_timestamp_ms(fr, fps=fps)
            ts_s = float(ts_ms) / 1000.0 if ts_ms is not None else float(fid) / float(max(1e-9, fps))

            frame_ids.append(int(fid))
            times_s.append(float(ts_s))
            lengths_px.append(float(d))
            strict.append(bool(acf >= min_conf and bcf >= min_conf))

        if len(lengths_px) < 8:
            segments.append(
                {
                    "name": name,
                    "a": a_name,
                    "b": b_name,
                    "indices": [a_idx, b_idx],
                    "unit": "px",
                    "n_samples": int(len(lengths_px)),
                    "baseline": {"median_px": None, "n_samples": 0, "method": None},
                    "flagged": False,
                    "note": "Insufficient samples (pose missing/low confidence).",
                }
            )
            continue

        arr = np.asarray(lengths_px, dtype=float)
        strict_mask = np.asarray(strict, dtype=bool)
        baseline_arr = arr[strict_mask] if bool(np.any(strict_mask)) else np.asarray([], dtype=float)
        baseline_method = "strict"
        if baseline_arr.size < 8:
            baseline_arr = arr
            baseline_method = "present"
        med = float(np.median(baseline_arr)) if baseline_arr.size else float(np.median(arr))
        if not math.isfinite(med) or med <= 0:
            continue

        rel_dev = np.abs(arr - med) / med
        bad = rel_dev > rel_thr
        bad_strict = bad & strict_mask
        bad_low_conf = bad & ~strict_mask

        clusters = _cluster_by_adjacency(frame_ids, bad)
        spike_clusters = [c for c in clusters if int(c.get("n_samples", 0)) <= 1]

        drift = None
        try:
            t = np.asarray(times_s, dtype=float)
            ok = np.isfinite(t) & np.isfinite(arr) & strict_mask
            if int(np.sum(ok)) >= 8:
                slope = float(np.polyfit(t[ok], arr[ok], 1)[0])  # px / s
                drift = {
                    "slope_px_per_s": slope,
                    "slope_over_median_per_s": float(slope / med) if med > 0 else None,
                }
        except Exception:
            drift = None

        flagged = bool(int(np.sum(bad_strict)) >= min_bad)
        likely = None
        if flagged:
            likely = "scale_or_swap_suspected"
        elif int(np.sum(bad_low_conf)) >= min_bad:
            likely = "occlusion_or_missing_data"

        segments.append(
            {
                "name": name,
                "a": a_name,
                "b": b_name,
                "indices": [a_idx, b_idx],
                "unit": "px",
                "n_samples": int(arr.size),
                "baseline": {
                    "median_px": float(med),
                    "n_samples": int(baseline_arr.size),
                    "method": baseline_method,
                },
                "std_px": float(np.std(baseline_arr)) if baseline_arr.size else float(np.std(arr)),
                "std_over_median": float(np.std(baseline_arr) / med) if baseline_arr.size and med > 0 else None,
                "p05_px": float(np.quantile(baseline_arr, 0.05)) if baseline_arr.size else float(np.quantile(arr, 0.05)),
                "p95_px": float(np.quantile(baseline_arr, 0.95)) if baseline_arr.size else float(np.quantile(arr, 0.95)),
                "rel_dev_threshold": float(rel_thr),
                "flagged_frames": [int(frame_ids[i]) for i in range(len(frame_ids)) if bool(bad[i])][:120],
                "flagged_fraction": float(np.mean(bad)) if bad.size else 0.0,
                "flagged_strict_fraction": float(np.mean(bad_strict[strict_mask])) if bool(np.any(strict_mask)) else 0.0,
                "clusters": clusters,
                "spike_clusters": spike_clusters[:12],
                "flagged": bool(flagged),
                "likely_issue": likely,
                "drift": drift,
            }
        )

    flagged_segments = [s.get("name") for s in segments if isinstance(s, dict) and bool(s.get("flagged"))]
    unstable = sorted(
        [s for s in segments if isinstance(s, dict) and s.get("baseline")],
        key=lambda s: (
            float(s.get("flagged_fraction") or 0.0),
            float(s.get("std_over_median") or 0.0),
        ),
        reverse=True,
    )

    return {
        "unit": "px",
        "landmark_space": str(landmark_space),
        "min_present_conf": float(present_conf),
        "min_confidence": float(min_conf),
        "rel_dev_threshold": float(rel_thr),
        "min_flagged_frames": int(min_bad),
        "summary": {
            "flagged_segments": flagged_segments,
            "top_unstable_segments": [u.get("name") for u in unstable[:6]],
        },
        "segments": segments,
        "interpretation_guide": [
            "Large oscillations across many segments: scaling/resize mismatch or mixed coordinate spaces.",
            "Spikes isolated to distal segments (wrists/ankles): occlusion snaps, identity swaps, or missing-data artifacts.",
            "Systematic drift across multiple segments: resizing/letterboxing errors or ROI remapping mistakes.",
        ],
        "notes": [
            "Perspective/foreshortening can change pixel lengths; use this as a heuristic, not a strict biomechanical invariant.",
            "Prefer ratio-based checks (e.g., left vs right upper-arm length) when camera angle varies strongly.",
        ],
    }


def _build_confidence_report(
    frames: list[dict[str, Any]],
    *,
    video_id: str,
    metadata: dict[str, Any],
    raw_conf: np.ndarray | None,
    final_conf: np.ndarray | None,
    confidence_threshold: float,
    valid_frame_threshold: float,
    min_present_conf: float = 0.01,
) -> dict[str, Any]:
    fps = float(metadata.get("fps") or 30.0)
    total = int(len(frames))
    landmark_space = detect_landmark_space(frames)

    mirrored_display_raw = get_env("POSE_MIRRORED_DISPLAY")
    mirrored_display = False
    if mirrored_display_raw is not None:
        mirrored_display = mirrored_display_raw.strip().lower() not in {"0", "false", "no", "off", ""}
    expected_relation = expected_left_lt_right_relation(mirrored_display=mirrored_display)

    # Geometry (inference input sizing / ROI usage).
    input_size_counts: dict[str, int] = {}
    roi_frames = 0
    roi_area_sum = 0.0
    roi_area_n = 0
    full_w = _finite_float(metadata.get("width"))
    full_h = _finite_float(metadata.get("height"))
    full_area = (float(full_w) * float(full_h)) if full_w and full_h and full_w > 0 and full_h > 0 else None
    for fr in frames:
        geom = fr.get("geometry") if isinstance(fr, dict) else None
        if not isinstance(geom, dict):
            continue
        iw = geom.get("input_width")
        ih = geom.get("input_height")
        try:
            iw_i = int(iw) if iw is not None else None
            ih_i = int(ih) if ih is not None else None
        except Exception:
            iw_i = ih_i = None
        if iw_i and ih_i and iw_i > 0 and ih_i > 0:
            key = f"{iw_i}x{ih_i}"
            input_size_counts[key] = int(input_size_counts.get(key, 0) + 1)
        roi = geom.get("roi_used")
        if isinstance(roi, (list, tuple)) and len(roi) == 4:
            try:
                x0, y0, x1, y1 = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
                if x1 > x0 and y1 > y0:
                    roi_frames += 1
                    if full_area:
                        roi_area_sum += float((x1 - x0) * (y1 - y0)) / float(full_area)
                        roi_area_n += 1
            except Exception:
                pass

    input_sizes_sorted = sorted(input_size_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    input_sizes = []
    for key, n in input_sizes_sorted[:5]:
        try:
            w_s, h_s = key.split("x", 1)
            input_sizes.append({"width": int(w_s), "height": int(h_s), "n_frames": int(n)})
        except Exception:
            input_sizes.append({"size": key, "n_frames": int(n)})

    missing_frames = int(sum(1 for fr in frames if not bool(fr.get("pose_present", True))))
    low_conf_frames = int(sum(1 for fr in frames if bool(fr.get("pose_present", True)) and not bool(fr.get("valid", True))))
    max_missing_streak = 0
    streak = 0
    for fr in frames:
        if not bool(fr.get("pose_present", True)):
            streak += 1
            max_missing_streak = max(max_missing_streak, streak)
        else:
            streak = 0

    suppressed_threshold = 0.021  # outlier-suppressed confidences are clamped to ~0.02
    key_indices = [int(i) for i in KEY_JOINTS.values()]
    suppressed_frames = 0
    if final_conf is not None and isinstance(final_conf, np.ndarray) and final_conf.size:
        try:
            key_conf = np.asarray(final_conf, dtype=float)[:, key_indices]
            suppressed_frames = int(np.sum(np.any(key_conf <= suppressed_threshold, axis=1)))
        except Exception:
            suppressed_frames = 0

    joint_summary: dict[str, dict[str, float | None]] = {}
    for name, idx in KEY_JOINTS.items():
        raw_vals: np.ndarray | None = None
        final_vals: np.ndarray | None = None
        if raw_conf is not None and isinstance(raw_conf, np.ndarray) and raw_conf.size:
            try:
                raw_vals = np.asarray(raw_conf, dtype=float)[:, int(idx)]
            except Exception:
                raw_vals = None
        if final_conf is not None and isinstance(final_conf, np.ndarray) and final_conf.size:
            try:
                final_vals = np.asarray(final_conf, dtype=float)[:, int(idx)]
            except Exception:
                final_vals = None

        def _stats(arr: np.ndarray | None) -> dict[str, float | None]:
            if arr is None or not isinstance(arr, np.ndarray) or arr.size == 0:
                return {
                    "mean": None,
                    "min": None,
                    "max": None,
                    "present_ratio": None,
                    "above_threshold_ratio": None,
                }
            finite = np.isfinite(arr)
            if not bool(np.any(finite)):
                return {"mean": None, "min": None, "max": None, "present_ratio": 0.0, "above_threshold_ratio": 0.0}
            vals = arr[finite]
            return {
                "mean": float(np.mean(vals)) if vals.size else None,
                "min": float(np.min(vals)) if vals.size else None,
                "max": float(np.max(vals)) if vals.size else None,
                "present_ratio": float(np.mean(vals >= float(min_present_conf))) if vals.size else 0.0,
                "above_threshold_ratio": float(np.mean(vals >= float(confidence_threshold))) if vals.size else 0.0,
            }

        joint_summary[name] = {"raw": _stats(raw_vals), "final": _stats(final_vals)}

    missing_clusters = _cluster_ranges(frames, predicate=lambda fr: not bool(fr.get("pose_present", True)))
    low_conf_clusters = _cluster_ranges(
        frames,
        predicate=lambda fr: bool(fr.get("pose_present", True)) and not bool(fr.get("valid", True)),
    )

    # Left/right order stability (flip/mirror diagnostics).
    lr_min_conf = float(max(0.25, confidence_threshold))

    def _lr_pair_stats(name: str, left_idx: int, right_idx: int) -> dict[str, object]:
        n = 0
        lt = 0
        gt = 0
        flips = 0
        prev: str | None = None
        for fr in frames:
            if not isinstance(fr, dict):
                continue
            lms = fr.get("landmarks")
            if not isinstance(lms, list) or len(lms) != 33:
                continue
            try:
                xl, _yl, _zl, cl = lms[int(left_idx)]
                xr, _yr, _zr, cr = lms[int(right_idx)]
            except Exception:
                continue
            try:
                xl_f = float(xl)
                xr_f = float(xr)
                cl_f = float(cl)
                cr_f = float(cr)
            except Exception:
                continue
            if not (math.isfinite(xl_f) and math.isfinite(xr_f) and math.isfinite(cl_f) and math.isfinite(cr_f)):
                continue
            if cl_f < lr_min_conf or cr_f < lr_min_conf:
                continue
            if xl_f == xr_f:
                continue
            rel = "<" if xl_f < xr_f else ">"
            n += 1
            if rel == "<":
                lt += 1
            else:
                gt += 1
            if prev is not None and rel != prev:
                flips += 1
            prev = rel

        if n <= 0:
            return {
                "pair": name,
                "left_index": int(left_idx),
                "right_index": int(right_idx),
                "n_samples": 0,
                "min_confidence": float(lr_min_conf),
                "fraction_left_lt_right": None,
                "fraction_left_gt_right": None,
                "majority_relation": None,
                "majority_fraction": None,
                "relation_flips": 0,
                "swap_suspected": False,
            }

        frac_lt = float(lt) / float(n)
        frac_gt = float(gt) / float(n)
        majority_relation = "<" if frac_lt >= frac_gt else ">"
        majority_fraction = float(max(frac_lt, frac_gt))
        # Heuristic: frequent flips or low majority indicates left/right identity swapping.
        swap_suspected = bool((n >= 20 and majority_fraction < 0.75) or (flips >= max(6, int(round(n * 0.15)))))

        return {
            "pair": name,
            "left_index": int(left_idx),
            "right_index": int(right_idx),
            "n_samples": int(n),
            "min_confidence": float(lr_min_conf),
            "fraction_left_lt_right": float(frac_lt),
            "fraction_left_gt_right": float(frac_gt),
            "majority_relation": str(majority_relation),
            "majority_fraction": float(majority_fraction),
            "relation_flips": int(flips),
            "swap_suspected": bool(swap_suspected),
        }

    lr_pairs = {name: _lr_pair_stats(name, *pair.indices) for name, pair in JAVELIN_JOINT_PAIRS.items()}
    swap_pairs = [k for k, v in lr_pairs.items() if isinstance(v, dict) and bool(v.get("swap_suspected"))]

    # Left/right sanity checks (continuity-based) collected during processing.
    lr_sanity_settings: dict[str, object] | None = None
    lr_swaps_total = 0
    lr_swap_frames = 0
    lr_uncertain_total = 0
    lr_uncertain_frames = 0
    lr_pair_swaps: dict[str, int] = {}
    lr_pair_uncertain: dict[str, int] = {}

    for fr in frames:
        if not isinstance(fr, dict):
            continue
        gate = fr.get("landmark_gate")
        if not isinstance(gate, dict):
            continue
        lr = gate.get("lr_sanity")
        if not isinstance(lr, dict):
            continue
        if lr_sanity_settings is None:
            lr_sanity_settings = {
                "enabled": bool(lr.get("enabled", True)),
                "auto_correct": bool(lr.get("auto_correct", True)),
                "min_confidence": _finite_float(lr.get("min_confidence")),
                "min_improvement_px": _finite_float(lr.get("min_improvement_px")),
            }
        applied_raw = lr.get("swaps_applied", 0)
        try:
            applied = int(applied_raw)
        except Exception:
            applied = 0
        swaps = lr.get("swaps_recommended")
        if applied > 0:
            lr_swaps_total += int(applied)
            lr_swap_frames += 1
            if isinstance(swaps, list):
                for name in swaps:
                    lr_pair_swaps[str(name)] = int(lr_pair_swaps.get(str(name), 0) + 1)

        uncertain = lr.get("uncertain_pairs")
        if isinstance(uncertain, list) and uncertain:
            lr_uncertain_total += int(len(uncertain))
            lr_uncertain_frames += 1
            for name in uncertain:
                lr_pair_uncertain[str(name)] = int(lr_pair_uncertain.get(str(name), 0) + 1)

    top_swap_pairs_by_frame = sorted(lr_pair_swaps.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
    top_uncertain_pairs_by_frame = sorted(lr_pair_uncertain.items(), key=lambda kv: (-kv[1], kv[0]))[:6]

    def _phase_conf_mean(indices: list[int], start: int, end: int) -> float:
        if final_conf is None or not isinstance(final_conf, np.ndarray) or final_conf.size == 0:
            return 0.0
        try:
            block = np.asarray(final_conf, dtype=float)[start : end + 1, indices]
            finite = np.isfinite(block)
            if not bool(np.any(finite)):
                return 0.0
            return float(np.mean(block[finite]))
        except Exception:
            return 0.0

    def _worst_joints(start: int, end: int) -> list[str]:
        if final_conf is None or not isinstance(final_conf, np.ndarray) or final_conf.size == 0:
            return []
        worst: list[tuple[float, str]] = []
        for name, idx in KEY_JOINTS.items():
            try:
                series = np.asarray(final_conf, dtype=float)[start : end + 1, int(idx)]
            except Exception:
                continue
            finite = np.isfinite(series)
            if not bool(np.any(finite)):
                score = 0.0
            else:
                vals = series[finite]
                score = float(np.mean(vals >= float(confidence_threshold))) if vals.size else 0.0
            worst.append((score, name))
        worst.sort(key=lambda t: t[0])
        return [name for (_score, name) in worst[:5]]

    def _cluster_payload(cluster: dict[str, int], *, kind: str) -> dict[str, Any]:
        start_pos = int(cluster.get("start_pos", 0))
        end_pos = int(cluster.get("end_pos", start_pos))
        start_frame = int(cluster["start_frame"])
        end_frame = int(cluster["end_frame"])
        start_pos = max(0, min(total - 1, start_pos))
        end_pos = max(0, min(total - 1, end_pos))
        n_frames = int(end_pos - start_pos + 1)
        duration_ms = float(n_frames) * (1000.0 / max(1e-9, fps))
        torso_mean = _phase_conf_mean([KEY_JOINTS[n] for n in TORSO_JOINTS], start_pos, end_pos)
        arm_mean = _phase_conf_mean([KEY_JOINTS[n] for n in ARM_JOINTS], start_pos, end_pos)
        leg_mean = _phase_conf_mean([KEY_JOINTS[n] for n in LEG_JOINTS], start_pos, end_pos)
        overall_mean = _phase_conf_mean(key_indices, start_pos, end_pos)
        suppressed = 0.0
        if final_conf is not None and isinstance(final_conf, np.ndarray) and final_conf.size:
            try:
                block = np.asarray(final_conf, dtype=float)[start_pos : end_pos + 1, key_indices]
                suppressed = float(np.mean(block <= suppressed_threshold))
            except Exception:
                suppressed = 0.0

        likely = "unknown"
        if kind == "missing_pose":
            likely = "no_pose_detected"
        else:
            if suppressed >= 0.08:
                likely = "background_snap_or_multi_person_confusion"
            elif torso_mean >= 0.55 and arm_mean < 0.35:
                likely = "upper_limb_occlusion_or_fast_motion"
            elif overall_mean < 0.30 and torso_mean < 0.35:
                likely = "motion_blur_or_low_light"
            elif leg_mean < 0.25 and torso_mean >= 0.45:
                likely = "lower_body_out_of_frame_or_occluded"

        return {
            "type": kind,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "n_frames": n_frames,
            "duration_ms": duration_ms,
            "worst_joints": _worst_joints(start_pos, end_pos),
            "confidence_means": {
                "torso": torso_mean,
                "arms": arm_mean,
                "legs": leg_mean,
                "overall": overall_mean,
            },
            "suppressed_ratio": suppressed,
            "likely_cause": likely,
        }

    clusters: list[dict[str, Any]] = []
    for c in missing_clusters:
        clusters.append(_cluster_payload(c, kind="missing_pose"))
    for c in low_conf_clusters:
        clusters.append(_cluster_payload(c, kind="low_confidence"))
    clusters.sort(key=lambda item: (item.get("start_frame", 0), item.get("type", "")))

    # Worst joints overall (sorted by fraction above threshold, then mean confidence).
    worst_overall: list[tuple[float, float, str]] = []
    for name, stats in joint_summary.items():
        final_stats = stats.get("final", {}) if isinstance(stats, dict) else {}
        above = final_stats.get("above_threshold_ratio")
        mean = final_stats.get("mean")
        above_f = float(above) if isinstance(above, (int, float)) else -1.0
        mean_f = float(mean) if isinstance(mean, (int, float)) else -1.0
        worst_overall.append((above_f, mean_f, name))
    worst_overall.sort(key=lambda t: (t[0], t[1]))

    return {
        "video_id": video_id,
        "generated_at_ms": float(time.time() * 1000.0),
        "video_metadata": {
            "fps": fps,
            "width": metadata.get("width"),
            "height": metadata.get("height"),
            "total_frames": metadata.get("total_frames"),
        },
        "inference_geometry": {
            "full_size": {"width": metadata.get("width"), "height": metadata.get("height")},
            "input_sizes": input_sizes,
            "roi_frames": int(roi_frames),
            "roi_mean_area_ratio": float(roi_area_sum / roi_area_n) if roi_area_n else 0.0,
            "notes": [
                "input_sizes reflect the actual image size fed into the pose model (full frame or ROI crop).",
                "roi_mean_area_ratio is ROI area divided by full-frame area when ROI cropping was used.",
            ],
        },
        "bone_length_invariants": _bone_length_invariants_report(
            frames,
            metadata=metadata,
            landmark_space=landmark_space,
            min_confidence=0.35,
            min_present_conf=min_present_conf,
            rel_dev_threshold=0.25,
            min_flagged_frames=5,
        ),
        "mirror_consistency": {
            "min_confidence": float(lr_min_conf),
            "mirrored_display": bool(mirrored_display),
            "expected_relation": str(expected_relation),
            "pairs": lr_pairs,
            "swap_pairs": swap_pairs,
            "notes": [
                "This checks left/right x-order stability (e.g., left_shoulder vs right_shoulder) in the stored landmarks.",
                "Frequent relation flips usually indicate left/right identity swaps (tracking confusion) or inconsistent mirroring.",
                "A consistent majority relation alone does NOT prove mirroring; it depends on camera viewpoint/orientation.",
            ],
        },
        "left_right_sanity": {
            "settings": lr_sanity_settings,
            "swaps_total": int(lr_swaps_total),
            "swap_frames": int(lr_swap_frames),
            "uncertain_total": int(lr_uncertain_total),
            "uncertain_frames": int(lr_uncertain_frames),
            "top_swap_pairs_by_frame": [{"pair": k, "n_frames": int(v)} for k, v in top_swap_pairs_by_frame],
            "top_uncertain_pairs_by_frame": [{"pair": k, "n_frames": int(v)} for k, v in top_uncertain_pairs_by_frame],
            "notes": [
                "Continuity-based checks only consider adjacent frames with adequate landmark confidence.",
                "Swaps are only auto-corrected when the continuity improvement exceeds a pixel threshold and confidence is high.",
                "Uncertain pairs indicate continuity improvement without enough confidence to auto-fix; review visually.",
            ],
        },
        "thresholds": {
            "confidence_threshold": float(confidence_threshold),
            "min_present_conf": float(min_present_conf),
            "valid_frame_threshold": float(valid_frame_threshold),
            "suppressed_confidence_threshold": float(suppressed_threshold),
        },
        "key_joints": [{"name": name, "index": int(idx)} for name, idx in KEY_JOINTS.items()],
        "counts": {
            "total_frames": total,
            "missing_pose_frames": missing_frames,
            "low_confidence_frames": low_conf_frames,
            "outlier_suppressed_frames": int(suppressed_frames),
            "max_missing_streak": int(max_missing_streak),
        },
        "bad_frame_clusters": clusters[:30],  # keep report compact
        "worst_joints": [name for (_above, _mean, name) in worst_overall[:6]],
        "joint_summary": joint_summary,
        "notes": [
            "Occlusion is often characterized by torso joints remaining confident while elbow/wrist confidence drops.",
            "Motion blur/lighting issues typically reduce confidence across most joints simultaneously.",
            "Multi-person/background confusion is often visible as outlier-suppressed joints (confidence clamped near 0).",
        ],
    }


def _write_confidence_outputs(
    out_root: Path,
    *,
    video_id: str,
    frames: list[dict[str, Any]],
    metadata: dict[str, Any],
    detector_timestamps_ms: list[float] | None,
    raw_conf: np.ndarray | None,
    final_conf: np.ndarray | None,
    confidence_threshold: float,
    valid_frame_threshold: float,
    min_present_conf: float = 0.01,
    write_jsonl: bool = False,
    include_full_confidences: bool = False,
) -> None:
    if not frames:
        return

    report = _build_confidence_report(
        frames,
        video_id=video_id,
        metadata=metadata,
        raw_conf=raw_conf,
        final_conf=final_conf,
        confidence_threshold=confidence_threshold,
        valid_frame_threshold=valid_frame_threshold,
        min_present_conf=min_present_conf,
    )
    report_path = out_root / "confidence_report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    if not write_jsonl:
        return

    jsonl_path = out_root / "confidence_log.jsonl"
    fps = float(metadata.get("fps") or 30.0)
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for i, frame in enumerate(frames):
            raw_row = raw_conf[i] if raw_conf is not None and i < int(getattr(raw_conf, "shape", [0])[0]) else None
            final_row = final_conf[i] if final_conf is not None and i < int(getattr(final_conf, "shape", [0])[0]) else None
            det_ts = None
            if detector_timestamps_ms and i < len(detector_timestamps_ms):
                det_ts = _finite_float(detector_timestamps_ms[i])

            record = {
                "frame_idx": frame.get("frame_idx"),
                "timestamp_ms": _frame_timestamp_ms(frame, fps=fps),
                "detector_timestamp_ms": det_ts,
                "pose_present": bool(frame.get("pose_present", True)),
                "valid": bool(frame.get("valid", True)),
                "landmarks_sane": bool(frame.get("landmarks_sane", True)),
                "optical_flow_applied": bool(
                    (frame.get("landmark_gate") or {}).get("optical_flow_applied") if isinstance(frame.get("landmark_gate"), dict) else False
                ),
                "summary": {
                    "raw": _confidence_summary(
                        raw_row,
                        confidence_threshold=confidence_threshold,
                        min_present_conf=min_present_conf,
                    ),
                    "final": _confidence_summary(
                        final_row,
                        confidence_threshold=confidence_threshold,
                        min_present_conf=min_present_conf,
                    ),
                },
                "key_joint_confidence": {
                    "raw": _key_joint_confidences(raw_row, include_full=False),
                    "final": _key_joint_confidences(final_row, include_full=False),
                },
            }
            geom = frame.get("geometry") if isinstance(frame, dict) else None
            if isinstance(geom, dict) and geom:
                record["geometry"] = geom
            bbox = frame.get("person_bbox") if isinstance(frame, dict) else None
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                record["person_bbox"] = [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]
            if include_full_confidences:
                record["full_confidence"] = {
                    "raw": _key_joint_confidences(raw_row, include_full=True),
                    "final": _key_joint_confidences(final_row, include_full=True),
                }
            handle.write(json.dumps(record, allow_nan=False))
            handle.write("\n")

def _coerce_landmark(value: object) -> Tuple[float, float, float, float]:
    if value is None:
        return (0.0, 0.0, 0.0, 0.0)
    if isinstance(value, dict):
        try:
            x = float(value.get("x", 0.0))
            y = float(value.get("y", 0.0))
            z = float(value.get("z", 0.0))
            c = float(value.get("visibility", value.get("confidence", value.get("c", 0.0))))
        except Exception:
            return (0.0, 0.0, 0.0, 0.0)
        return (x, y, z, c)
    if isinstance(value, (list, tuple)) and len(value) >= 4:
        try:
            return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))
        except Exception:
            return (0.0, 0.0, 0.0, 0.0)
    return (0.0, 0.0, 0.0, 0.0)


def _sanitize_landmarks(
    landmarks: object,
    *,
    expected_len: int = 33,
    min_present_conf: float = 0.01,
) -> tuple[list[tuple[float, float, float, float]], bool, bool, dict[str, object]]:
    """Return a fixed-length landmark list with finite floats only.

    - Ensures length == expected_len by padding/truncating.
    - Replaces any non-finite x/y/z/conf with 0 and sets conf to 0.
    - Returns (sanitized_landmarks, pose_present, sane, info).
    """

    info: dict[str, object] = {"missing": False, "original_len": None, "non_finite": 0, "padded": 0, "truncated": 0}
    if not isinstance(landmarks, (list, tuple)):
        info["missing"] = True
        raw: list[object] = []
    else:
        raw = list(landmarks)
    info["original_len"] = int(len(raw))

    if len(raw) < expected_len:
        info["padded"] = int(expected_len - len(raw))
        raw = raw + [None] * (expected_len - len(raw))
    elif len(raw) > expected_len:
        info["truncated"] = int(len(raw) - expected_len)
        raw = raw[:expected_len]

    out: list[tuple[float, float, float, float]] = []
    confs: list[float] = []
    non_finite = 0
    for item in raw:
        x, y, z, c = _coerce_landmark(item)
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(c)):
            non_finite += 1
            x, y, z, c = 0.0, 0.0, 0.0, 0.0
        if c < 0.0:
            c = 0.0
        out.append((float(x), float(y), float(z), float(c)))
        confs.append(float(c))

    info["non_finite"] = int(non_finite)
    pose_present = bool(any(conf > float(min_present_conf) for conf in confs))
    if pose_present and landmarks_collapse_to_corner(out, min_conf=float(min_present_conf)):
        info["corner_collapse"] = True
        out = [(0.0, 0.0, 0.0, 0.0) for _ in range(expected_len)]
        pose_present = False
    sane = bool(not info["missing"] and int(info["original_len"] or 0) == expected_len and non_finite == 0)
    return out, pose_present, sane, info


class PosePipeline:
    """Orchestrates frame extraction, pose detection, smoothing, and export."""

    def __init__(self, detector: Optional[PoseDetector] = None) -> None:
        self.detector = detector or PoseDetector()
        self._external_detector = detector is not None
        self._interrupted = False
        # `signal.signal()` only works in the main thread; the webapp runs this
        # pipeline inside a background thread via ThreadPoolExecutor.
        if threading.current_thread() is threading.main_thread():
            try:
                signal.signal(signal.SIGINT, self._handle_interrupt)
            except Exception:
                # Best-effort: interruptions are optional, so don't fail init.
                pass

    def _handle_interrupt(self, signum, frame) -> None:  # type: ignore[override]
        self._interrupted = True
        logger.warning("Interrupt received; will stop after current frame.")

    def process_video(
        self,
        video_path: str | Path,
        video_id: str,
        output_dir: str | Path,
        *,
        max_retries: int = 2,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> Dict[str, Any]:
        """Process a video and emit smoothed pose data to JSON."""
        def _truthy(value: str | None, *, default: bool = False) -> bool:
            if value is None:
                return bool(default)
            return value.strip().lower() not in {"0", "false", "no", "off", ""}

        confidence_log_enabled = _truthy(get_env("POSE_CONFIDENCE_LOG"), default=False)
        confidence_log_full = _truthy(get_env("POSE_CONFIDENCE_LOG_FULL"), default=False)

        path = Path(video_path)
        out_root = Path(output_dir) / video_id
        out_root.mkdir(parents=True, exist_ok=True)
        output_path = out_root / "pose_data.json"
        warnings: List[str] = []

        try:
            validation = validate_video_readable(path)
            metadata = get_video_metadata(path)
        except Exception as exc:
            logger.error("Video validation failed for %s: %s", path, exc)
            return {"status": "error", "error": str(exc), "output_path": str(output_path)}

        frames_records: List[Dict[str, Any]] = []
        coords_sequence: List[np.ndarray] = []
        confidence_sequence: List[np.ndarray] = []
        detector_timestamps_ms: list[float] = []
        per_frame_conf_avg: List[float] = []
        missing_streak = 0
        max_missing_streak = 0
        missing_frames_total = 0
        fatal_error: str | None = None
        flow_refiner: OpticalFlowLandmarkRefiner | None = None
        flow_enabled = False

        try:
            total_frames = int(validation.get("total_frames") or metadata.get("total_frames") or 0)
            assumed_fps_raw = get_env("POSE_ASSUMED_FPS")
            time_scale_raw = get_env("POSE_TIME_SCALE")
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
            # Default to a mild "slow-motion" tracker timestamp scaling for the
            # MediaPipe Tasks backend. This often improves stability for very fast
            # throws (arm behind head / rapid elbow-wrist motion) without changing
            # the actual video frames or the timestamps stored in the output JSON.
            if time_scale is None:
                backend = str(getattr(self.detector, "_backend", "") or "").strip().lower()
                if backend == "pose_landmarker":
                    time_scale = 0.5

            max_missing_frames_raw = get_env("POSE_MAX_CONSECUTIVE_MISSING_FRAMES")
            max_missing_seconds_raw = get_env("POSE_MAX_CONSECUTIVE_MISSING_SECONDS")
            max_missing_frames: int | None = None
            if max_missing_frames_raw:
                try:
                    max_missing_frames = int(float(max_missing_frames_raw))
                except Exception:
                    max_missing_frames = None
            if max_missing_frames is None:
                # 2s is a *reacquisition* window, not a reason to abort a clip
                # that already tracked successfully. Cold-start (never acquired
                # a pose) still fails after this many consecutive misses.
                max_missing_seconds = 2.0
                if max_missing_seconds_raw:
                    try:
                        max_missing_seconds = float(max_missing_seconds_raw)
                    except Exception:
                        max_missing_seconds = 2.0
                fps_for_limit = float(metadata.get("fps") or 30.0)
                max_missing_frames = int(max(10, round(max_missing_seconds * max(1.0, fps_for_limit))))
            if max_missing_frames is not None and max_missing_frames < 0:
                max_missing_frames = 0

            # IMPORTANT: Optical flow refinement is DISABLED by default.
            # MediaPipe's native VIDEO mode tracking + post-processing filters
            # (One Euro, Kalman) provide better results without the complexity
            # and potential issues of frame-by-frame optical flow correction.
            # Set POSE_OPTICAL_FLOW=1 to enable if needed for specific use cases.
            flow_enabled = _truthy(get_env("POSE_OPTICAL_FLOW"), default=False)
            if flow_enabled:
                logger.info("Optical flow refinement enabled (POSE_OPTICAL_FLOW=1)")
                flow_refiner = OpticalFlowLandmarkRefiner(
                    enabled=True,
                    confidence_threshold=float(CONFIDENCE_THRESHOLD),
                )

            lr_sanity_enabled = _truthy(get_env("POSE_LR_SANITY"), default=True)
            lr_auto_correct = _truthy(get_env("POSE_LR_AUTO_CORRECT"), default=True)

            # IMPORTANT: Calibrated post-processing is DISABLED by default.
            # The elite calibration profile stores bone lengths and per-frame
            # velocity caps in *normalized image units* learned from a handful of
            # elite reference clips. Those values are camera-framing dependent:
            # applied to a video shot at a different distance/zoom they flag
            # nearly every frame as an outlier and drag joints off the athlete
            # (measured ~10 corrections/frame on real uploads).
            # Set POSE_CALIBRATED_POST=1 to opt in for footage matching the
            # calibration framing.
            calibrated_enabled = _truthy(get_env("POSE_CALIBRATED_POST"), default=False)
            calibrated_processor: CalibratedPostProcessor | None = None
            if calibrated_enabled:
                try:
                    init_calibration()
                    calibrated_processor = CalibratedPostProcessor(
                        bone_length_tolerance=2.5,
                        velocity_tolerance=1.5,
                        correct_outliers=True,
                        interpolate_low_confidence=True,
                        min_confidence=float(CONFIDENCE_THRESHOLD),
                    )
                    logger.info("Calibrated post-processor enabled (elite throw profiles loaded)")
                except Exception as exc:
                    logger.warning("Failed to initialize calibrated post-processor: %s", exc)
                    calibrated_processor = None

            # IMPORTANT: Phase-aware enforcement is DISABLED by default for the
            # same reason as the calibrated post-processor above: its velocity/
            # position constraints are learned in normalized image units from
            # elite reference clips and corrupt landmarks on differently framed
            # footage. Set POSE_PHASE_ENFORCER=1 to opt in.
            phase_enforcer_enabled = _truthy(get_env("POSE_PHASE_ENFORCER"), default=False)
            phase_enforcer: PhaseAwareEnforcer | None = None
            if phase_enforcer_enabled:
                try:
                    init_phase_model()
                    fps_for_enforcer = float(metadata.get("fps") or 30.0)
                    phase_enforcer = create_phase_enforcer(fps=fps_for_enforcer)
                    logger.info("Phase-aware enforcer enabled (elite phase model loaded)")
                except Exception as exc:
                    logger.warning("Failed to initialize phase enforcer: %s", exc)
                    phase_enforcer = None

            def _get_float_env_lr(name: str, default: float) -> float:
                raw = get_env(name)
                if raw is None:
                    return float(default)
                try:
                    val = float(raw)
                except Exception:
                    return float(default)
                if not math.isfinite(val):
                    return float(default)
                return float(val)

            lr_min_confidence = _get_float_env_lr("POSE_LR_MIN_CONFIDENCE", 0.35)
            lr_min_improvement_px = _get_float_env_lr("POSE_LR_MIN_IMPROVEMENT_PX", 18.0)

            processed_frames = 0
            last_progress_cb = 0.0
            prev_lr_landmarks: list[tuple[float, float, float, float]] | None = None
            prev_lr_frame_idx: int | None = None
            lr_sanity_swaps_total = 0
            lr_sanity_swaps_frames = 0
            lr_sanity_uncertain_total = 0
            lr_sanity_uncertain_frames = 0
            acquired_pose_frames = 0
            reacquire_reset_done = False
            reacquire_frames = 10
            if max_missing_frames and max_missing_frames > 0:
                reacquire_frames = max(3, min(10, int(max_missing_frames)))
            def _report_progress() -> None:
                nonlocal last_progress_cb
                if progress_callback is None:
                    return
                if total_frames <= 0:
                    return
                now = time.monotonic()
                # Keep callback overhead low; webapp polls ~1.5s anyway.
                if now - last_progress_cb < 0.15 and processed_frames < total_frames:
                    return
                last_progress_cb = now
                try:
                    progress_callback(int(processed_frames), int(total_frames))
                except Exception:
                    # Progress reporting must never break processing.
                    pass

            with Progress() as progress:
                task = progress.add_task(f"Processing {path.name}", total=total_frames or None)
                for frame_idx, timestamp_ms, frame in extract_frames(path, fps=metadata["fps"]):
                    if self._interrupted:
                        warnings.append("Processing interrupted by user.")
                        break

                    retries = 0
                    result = None
                    # Optional "slow motion" timestamping for the pose tracker.
                    # Note: this does not change the video frames; it only affects
                    # the temporal assumptions of the tracking backend.
                    detector_ts_ms = float(timestamp_ms)
                    if assumed_fps and assumed_fps > 0:
                        detector_ts_ms = float(frame_idx) * (1000.0 / float(assumed_fps))
                    if time_scale and time_scale > 0:
                        detector_ts_ms = detector_ts_ms * float(time_scale)
                    while retries <= max_retries and result is None:
                        try:
                            result = self.detector.process_frame(frame, timestamp_ms=detector_ts_ms)
                        except Exception as exc:
                            retries += 1
                            logger.warning("Frame %s failed (attempt %s/%s): %s", frame_idx, retries, max_retries, exc)
                            # On timestamp monotonicity errors, bump by 1ms per
                            # retry so MediaPipe's VIDEO mode accepts the frame.
                            if "monoton" in str(exc).lower():
                                detector_ts_ms = detector_ts_ms + 1.0
                            if retries > max_retries:
                                warnings.append(f"Frame {frame_idx} failed after {max_retries} retries: {exc}")
                                break

                    if result is None:
                        warnings.append(f"Frame {frame_idx} produced no detector result; treating as a missing pose.")
                        result = {
                            "frame_idx": int(frame_idx),
                            "timestamp": 0.0,
                            "landmarks": [(0.0, 0.0, 0.0, 0.0) for _ in range(33)],
                            "hands_data": {"left": [], "right": []},
                            "pose_confidence_avg": 0.0,
                        }
                        if hasattr(self.detector, "reset_tracking_state"):
                            try:
                                self.detector.reset_tracking_state(recreate=False)
                            except Exception as reset_exc:
                                logger.warning("Detector reset after empty result failed: %s", reset_exc)

                    stop_after_frame = False
                    raw_landmarks = result.get("landmarks") if isinstance(result, dict) else None
                    landmarks_pre, pose_present_pre, sane_pre, gate_info_pre = _sanitize_landmarks(raw_landmarks)

                    landmarks_flow = landmarks_pre
                    flow_applied = False
                    if flow_refiner is not None and flow_refiner.enabled:
                        try:
                            landmarks_flow = flow_refiner.refine(
                                frame,
                                list(landmarks_pre),
                                person_bbox=result.get("person_bbox") if isinstance(result, dict) else None,
                            )
                            flow_applied = True
                        except Exception as exc:
                            warnings.append(f"Optical-flow refinement disabled after error: {exc}")
                            flow_refiner.enabled = False
                            flow_enabled = False

                    landmarks, pose_present, sane, gate_info_post = _sanitize_landmarks(landmarks_flow)
                    gate_info = {
                        "pre": gate_info_pre,
                        "post": gate_info_post,
                        "pose_present_pre": bool(pose_present_pre),
                        "landmarks_sane_pre": bool(sane_pre),
                        "optical_flow_applied": bool(flow_applied),
                    }

                    if lr_sanity_enabled and bool(pose_present) and prev_lr_landmarks is not None and prev_lr_frame_idx is not None:
                        adjacent = False
                        try:
                            adjacent = int(frame_idx) == int(prev_lr_frame_idx) + 1
                        except Exception:
                            adjacent = False

                        if adjacent:
                            try:
                                height, width = int(frame.shape[0]), int(frame.shape[1])
                            except Exception:
                                height, width = int(metadata.get("height") or 0), int(metadata.get("width") or 0)

                            decisions = left_right_swap_decisions(
                                landmarks,
                                prev_lr_landmarks,
                                width=int(max(1, width)),
                                height=int(max(1, height)),
                                pairs=DEFAULT_LR_PAIRS,
                                min_improvement_px=float(lr_min_improvement_px),
                                min_confidence=float(lr_min_confidence),
                                include_details=False,
                            )
                            swaps = decisions.get("swaps") if isinstance(decisions, dict) else None
                            uncertain = decisions.get("uncertain") if isinstance(decisions, dict) else None

                            swaps_list = [str(s) for s in swaps] if isinstance(swaps, list) else []
                            uncertain_list = [str(s) for s in uncertain] if isinstance(uncertain, list) else []

                            applied = 0
                            if lr_auto_correct and swaps_list:
                                logger.debug(
                                    "Frame %s: L/R swap detection recommends swaps=%s, uncertain=%s",
                                    frame_idx, swaps_list, uncertain_list,
                                )
                                applied = int(
                                    apply_named_left_right_swaps(
                                        landmarks,
                                        pairs_to_swap=swaps_list,
                                        pairs=DEFAULT_LR_PAIRS,
                                    )
                                )
                                if applied > 0:
                                    logger.info(
                                        "Frame %s: Applied %s L/R swap(s) for pairs: %s",
                                        frame_idx, applied, swaps_list,
                                    )

                            if applied > 0:
                                lr_sanity_swaps_total += int(applied)
                                lr_sanity_swaps_frames += 1
                            if uncertain_list:
                                lr_sanity_uncertain_total += int(len(uncertain_list))
                                lr_sanity_uncertain_frames += 1
                                logger.debug(
                                    "Frame %s: Uncertain L/R pairs (low confidence): %s",
                                    frame_idx, uncertain_list,
                                )

                            if applied > 0 or uncertain_list:
                                gate_info["lr_sanity"] = {
                                    "enabled": True,
                                    "auto_correct": bool(lr_auto_correct),
                                    "min_confidence": float(lr_min_confidence),
                                    "min_improvement_px": float(lr_min_improvement_px),
                                    "swaps_recommended": swaps_list,
                                    "swaps_applied": int(applied),
                                    "uncertain_pairs": uncertain_list,
                                }

                            # CRITICAL: Synchronize the optical flow refiner's internal state
                            # with the pipeline's post-L/R-swap landmarks. Without this,
                            # the refiner would use pre-swap landmarks for the next frame,
                            # causing desynchronization and tracking errors.
                            if flow_refiner is not None and applied > 0:
                                flow_refiner.update_landmarks(landmarks)
                                logger.debug(
                                    "Frame %s: Synchronized optical flow refiner state after L/R swap",
                                    frame_idx,
                                )

                    # Apply calibrated post-processing (elite throw profile validation)
                    if calibrated_processor is not None and pose_present:
                        try:
                            landmarks = calibrated_processor.process(landmarks)
                            gate_info["calibrated_post"] = {
                                "applied": True,
                                "corrections": calibrated_processor.corrections_made,
                                "outliers": calibrated_processor.outliers_detected,
                            }
                        except Exception as exc:
                            logger.warning("Frame %s: Calibrated post-processing failed: %s", frame_idx, exc)

                    # Apply phase-aware enforcement (phase detection + constraints)
                    if phase_enforcer is not None and pose_present:
                        try:
                            landmarks, phase_result = phase_enforcer.process_frame(landmarks, frame_idx)
                            gate_info["phase_enforcer"] = {
                                "applied": True,
                                "phase": phase_result.phase,
                                "phase_confidence": phase_result.phase_confidence,
                                "corrections": phase_result.corrections_applied,
                                "valid": phase_result.is_valid,
                            }
                        except Exception as exc:
                            logger.warning("Frame %s: Phase enforcement failed: %s", frame_idx, exc)

                    if not pose_present:
                        missing_frames_total += 1
                        missing_streak += 1
                        max_missing_streak = max(max_missing_streak, missing_streak)
                        # Avoid flooding logs; emit on streak start and periodic milestones.
                        if missing_streak in {1, 15, 30, 60}:
                            logger.warning(
                                "Pose not detected in frame %s (streak=%s).",
                                frame_idx,
                                missing_streak,
                            )
                        # After a sustained miss, reset tracker/ROI/timestamps so
                        # VIDEO-mode state and a corner-locked ROI cannot poison
                        # the frames that follow.
                        if missing_streak >= reacquire_frames and not reacquire_reset_done:
                            logger.info(
                                "Resetting detector after %s missing frames so pose can be re-acquired.",
                                missing_streak,
                            )
                            if hasattr(self.detector, "reset_tracking_state"):
                                try:
                                    self.detector.reset_tracking_state(recreate=True)
                                except Exception as reset_exc:
                                    logger.warning("Detector reacquire reset failed: %s", reset_exc)
                                    if hasattr(self.detector, "_last_video_ts"):
                                        self.detector._last_video_ts = -1
                            elif hasattr(self.detector, "_last_video_ts"):
                                self.detector._last_video_ts = -1
                            reacquire_reset_done = True
                        if max_missing_frames and max_missing_frames > 0 and missing_streak >= max_missing_frames:
                            # Only abort when the clip never acquired a pose.
                            # A mid-video 2s blink after successful tracking is a
                            # gap to recover from, not an untrackable video.
                            if acquired_pose_frames <= 0:
                                fatal_error = (
                                    f"Pose not detected for {missing_streak} consecutive frames "
                                    f"(max={max_missing_frames}). Video appears untrackable."
                                )
                                warnings.append(fatal_error)
                                stop_after_frame = True
                            elif missing_streak == max_missing_frames:
                                warnings.append(
                                    f"Pose missing for {missing_streak} consecutive frames after "
                                    f"{acquired_pose_frames} tracked frames; continuing and attempting re-acquisition."
                                )
                    else:
                        missing_streak = 0
                        reacquire_reset_done = False
                        acquired_pose_frames += 1
                        prev_lr_landmarks = list(landmarks)
                        prev_lr_frame_idx = int(frame_idx)
                    if not pose_present:
                        prev_lr_landmarks = None
                        prev_lr_frame_idx = None
                        # Reset optical flow refiner state after consecutive missing frames
                        # to ensure clean restart when pose detection resumes.
                        if flow_refiner is not None and missing_streak >= 3:
                            flow_refiner.reset()
                    coords = np.array([[x, y, z] for (x, y, z, _conf) in landmarks], dtype=float)
                    confidences = np.array([conf for (_x, _y, _z, conf) in landmarks], dtype=float)
                    if not pose_present:
                        # Store missing poses as NaN, not (0,0), so Kalman/smoothing
                        # cannot pull joints toward the origin/corners.
                        coords[:] = np.nan
                        confidences[:] = 0.0

                    conf_valid_ratio = float(np.mean(confidences >= CONFIDENCE_THRESHOLD))
                    is_valid = conf_valid_ratio >= VALID_FRAME_THRESHOLD
                    if not is_valid:
                        warning_msg = (
                            f"Frame {frame_idx} low confidence: "
                            f"{conf_valid_ratio*100:.1f}% landmarks >= {CONFIDENCE_THRESHOLD}"
                        )
                        warnings.append(warning_msg)
                        logger.warning(warning_msg)

                    frames_records.append(
                        {
                            "frame_idx": frame_idx,
                            "timestamp_ms": timestamp_ms,
                            "detector_timestamp_ms": detector_ts_ms,
                            "landmarks": landmarks,
                            "valid": bool(is_valid),
                            "pose_present": bool(pose_present),
                            "landmarks_sane": bool(sane),
                            "landmark_gate": gate_info,
                            "person_bbox": result.get("person_bbox") if isinstance(result, dict) else None,
                            "geometry": result.get("geometry") if isinstance(result, dict) else None,
                        }
                    )
                    coords_sequence.append(coords)
                    confidence_sequence.append(confidences)
                    detector_timestamps_ms.append(float(detector_ts_ms))
                    pose_conf_avg = float(result.get("pose_confidence_avg", 0.0)) if isinstance(result, dict) else 0.0
                    if not np.isfinite(pose_conf_avg):
                        pose_conf_avg = 0.0
                    per_frame_conf_avg.append(pose_conf_avg)
                    processed_frames += 1
                    progress.update(task, advance=1)
                    _report_progress()
                    if stop_after_frame:
                        break
        finally:
            if not self._external_detector:
                self.detector.close()

        if fatal_error:
            landmark_space = detect_landmark_space(frames_records)
            processing_stats = {
                "total_frames": len(frames_records),
                "valid_frames": sum(1 for fr in frames_records if fr.get("valid")),
                "avg_confidence": float(np.mean(per_frame_conf_avg)) if per_frame_conf_avg else 0.0,
                "missing_frames_total": int(missing_frames_total),
                "max_missing_streak": int(max_missing_streak),
                "fatal_error": fatal_error,
            }
            try:
                conf_raw = np.stack(confidence_sequence, axis=0) if confidence_sequence else None
            except Exception:
                conf_raw = None
            try:
                _write_confidence_outputs(
                    out_root,
                    video_id=video_id,
                    frames=frames_records,
                    metadata=metadata,
                    detector_timestamps_ms=detector_timestamps_ms,
                    raw_conf=conf_raw,
                    final_conf=conf_raw,
                    confidence_threshold=float(CONFIDENCE_THRESHOLD),
                    valid_frame_threshold=float(VALID_FRAME_THRESHOLD),
                    min_present_conf=0.01,
                    write_jsonl=bool(confidence_log_enabled),
                    include_full_confidences=bool(confidence_log_full),
                )
            except Exception as exc:
                warnings.append(f"Failed to write confidence logs: {exc}")
            output_payload = {
                "video_id": video_id,
                "video_metadata": metadata,
                "landmark_space": landmark_space,
                "canonical_space": CANONICAL_SPACE_FRAME_PX,
                "frames": frames_records,
                "processing_stats": processing_stats,
                "warnings": warnings,
                "error": fatal_error,
                "tracking_settings": {
                    "pose_assumed_fps": float(assumed_fps) if assumed_fps and assumed_fps > 0 else None,
                    "pose_time_scale": float(time_scale) if time_scale and time_scale > 0 else None,
                    "pose_optical_flow": bool(flow_enabled),
                    "pose_left_right_sanity": bool(lr_sanity_enabled),
                    "pose_left_right_auto_correct": bool(lr_auto_correct),
                    "pose_left_right_min_confidence": float(lr_min_confidence),
                    "pose_left_right_min_improvement_px": float(lr_min_improvement_px),
                },
            }
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(output_payload, indent=2, allow_nan=False), encoding="utf-8")
            return {"status": "error", "error": fatal_error, "output_path": str(output_path), "warnings": warnings}

        if not frames_records:
            return {"status": "error", "error": "No frames processed.", "output_path": str(output_path)}

        # Apply smoothing to xyz coordinates; keep original confidences.
        coords_array = np.stack(coords_sequence, axis=0)
        conf_array = np.stack(confidence_sequence, axis=0)
        outliers = np.zeros_like(conf_array, dtype=bool)
        smoothing_method = (get_env("POSE_SMOOTHER") or "one_euro").strip().lower()
        smoothing_report: dict[str, object] | None = None
        try:
            # Robust occlusion handling:
            # - detect bone-length outliers (common when an arm is behind the head)
            # - treat them as missing and interpolate
            # - apply Kalman smoothing with gating to reject implausible jumps
            outliers_bl_arm = bone_length_outlier_mask(
                coords_array,
                conf_array,
                confidence_threshold=CONFIDENCE_THRESHOLD,
                bones=ARM_BONES,
                ratio_range=(0.65, 1.35),  # Tighter: catches snaps without foreshortening FPs
                min_samples=10,
            )
            outliers_bl_leg = bone_length_outlier_mask(
                coords_array,
                conf_array,
                confidence_threshold=CONFIDENCE_THRESHOLD,
                bones=LEG_BONES,
                ratio_range=(0.60, 1.45),  # Slightly tighter for legs
                min_samples=10,
            )
            outliers_bl = outliers_bl_arm | outliers_bl_leg

            fps_val = float(metadata.get("fps") or 30.0)
            abs_thr = 0.12 * (30.0 / max(1e-9, fps_val))  # normalized units per frame
            abs_thr = float(np.clip(abs_thr, 0.03, 0.20))
            outliers_disp = joint_displacement_outlier_mask(
                coords_array,
                conf_array,
                confidence_threshold=CONFIDENCE_THRESHOLD,
                joint_indices=OUTLIER_JOINT_INDICES,
                iqr_factor=6.0,
                absolute_threshold=abs_thr,
                min_samples=12,
            )
            outliers = outliers_bl | outliers_disp
            if bool(np.any(outliers_bl)):
                warnings.append(
                    f"Detected {int(np.sum(outliers_bl))} bone-length outliers; applied occlusion-robust smoothing."
                )
            if bool(np.any(outliers_disp)):
                warnings.append(
                    f"Detected {int(np.sum(outliers_disp))} displacement outliers; filtered background snaps."
                )

            invalid = (~np.isfinite(conf_array)) | (conf_array < float(CONFIDENCE_THRESHOLD)) | outliers
            coords_masked = coords_array.copy()
            coords_masked[invalid] = np.nan
            conf_masked = conf_array.copy()
            conf_masked[invalid] = 0.0

            # Only bridge short dropouts (~0.4s). Longer gaps stay NaN so the
            # Kalman stage holds position instead of synthesising a glide
            # between unrelated poses (occlusions, athlete off-frame, cuts).
            fill_gap_frames = int(max(3, round(0.4 * fps_val)))
            filled = fill_low_confidence_landmarks(
                coords_masked,
                conf_masked,
                confidence_threshold=CONFIDENCE_THRESHOLD,
                max_gap_frames=fill_gap_frames,
            )

            # Use interpolated points as "weak" measurements to keep the filter stable.
            conf_for_kalman = conf_array.copy()
            conf_for_kalman[invalid] = 0.05
            kalman_fps = float(metadata.get("fps") or 30.0)
            if assumed_fps and assumed_fps > 0:
                kalman_fps = float(assumed_fps)
            if time_scale and time_scale > 0:
                kalman_fps = kalman_fps / float(time_scale)
            kalman = kalman_smooth_landmarks(
                filled,
                conf_for_kalman,
                fps=kalman_fps,
                confidence_threshold=CONFIDENCE_THRESHOLD,
                process_noise=1e-4,
                measurement_noise=5e-4,
                mahalanobis_threshold=12.0,  # Tighter gate rejects larger position jumps
            )

            # Reduce confidence for any measurement we had to "repair" so downstream
            # smoothing can be more aggressive when points are unreliable.
            conf_out = conf_array.copy()
            conf_out[outliers] = np.minimum(conf_out[outliers], 0.02)
            conf_out[conf_array < float(CONFIDENCE_THRESHOLD)] = np.minimum(
                conf_out[conf_array < float(CONFIDENCE_THRESHOLD)], 0.10
            )

            if smoothing_method in ("none", "off", "false", "0"):
                smoothed = kalman
            elif smoothing_method in ("savgol", "sgolay", "savgol_filter"):
                smoothed = smooth_landmarks(kalman, window_length=FRAME_SMOOTHING_WINDOW, polyorder=2)
            else:
                # Default: One Euro filter (adaptive: smooth when slow, responsive when fast).
                def _get_float_env(key: str, default: float) -> float:
                    raw = get_env(key)
                    if raw is None:
                        return float(default)
                    try:
                        return float(raw)
                    except Exception:
                        return float(default)

                # Lower min_cutoff_hz (0.8 vs 1.3) removes more static jitter while
                # the higher beta (0.6 vs 0.45) keeps fast throw movements crisp.
                min_cutoff_hz = _get_float_env("POSE_ONE_EURO_MIN_CUTOFF_HZ", 0.8)
                beta = _get_float_env("POSE_ONE_EURO_BETA", 0.6)
                d_cutoff_hz = _get_float_env("POSE_ONE_EURO_D_CUTOFF_HZ", 1.0)
                conf_floor = _get_float_env("POSE_ONE_EURO_CONF_FLOOR", 0.05)
                low_ratio = _get_float_env("POSE_ONE_EURO_LOW_CONF_RATIO", 0.35)
                smoothed = one_euro_smooth_landmarks(
                    kalman,
                    conf_out,
                    fps=kalman_fps,
                    min_cutoff_hz=min_cutoff_hz,
                    beta=beta,
                    d_cutoff_hz=d_cutoff_hz,
                    confidence_floor=conf_floor,
                    min_cutoff_low_conf_ratio=low_ratio,
                )

            try:
                smoothing_report = {
                    "method": smoothing_method,
                    "qc": smoothing_quality_report(
                        coords_array,
                        smoothed,
                        conf_out,
                        fps=kalman_fps,
                        joints=list(KEY_JOINTS.items()),
                        confidence_threshold=float(CONFIDENCE_THRESHOLD),
                    ),
                }
            except Exception as exc:
                warnings.append(f"Failed to compute smoothing QC report: {exc}")
        except Exception as exc:
            warnings.append(f"Smoothing failed; emitting raw landmarks. Error: {exc}")
            logger.warning("Smoothing failed: %s", exc)
            smoothed = coords_array

        # Reduce confidence for any measurement we had to "repair" so the UI can
        # avoid drawing landmarks that would otherwise appear to jump to random
        # background objects (even if MediaPipe reported high confidence).
        if "conf_out" not in locals():
            conf_out = conf_array.copy()
            conf_out[outliers] = np.minimum(conf_out[outliers], 0.02)
            conf_out[conf_array < float(CONFIDENCE_THRESHOLD)] = np.minimum(
                conf_out[conf_array < float(CONFIDENCE_THRESHOLD)], 0.10
            )

        # Inject smoothed coordinates back into frame records (with corrected conf).
        for idx, frame_record in enumerate(frames_records):
            sm_coords = smoothed[idx]
            confs = conf_out[idx]
            repaired = 0
            out_landmarks: list[tuple[float, float, float, float]] = []
            pose_present = False
            for (x, y, z), conf in zip(sm_coords, confs):
                xf = float(x)
                yf = float(y)
                zf = float(z)
                cf = float(conf)
                if not (math.isfinite(xf) and math.isfinite(yf) and math.isfinite(zf) and math.isfinite(cf)):
                    repaired += 1
                    xf, yf, zf, cf = 0.0, 0.0, 0.0, 0.0
                if cf < 0.0:
                    cf = 0.0
                if cf > 0.01:
                    pose_present = True
                out_landmarks.append((xf, yf, zf, cf))
            frame_record["landmarks"] = out_landmarks
            # `pose_present` is used by the UI to decide whether to draw anchors
            # or hold the last-known-good pose.
            frame_record["pose_present"] = bool(pose_present)
            frame_record["landmarks_sane"] = bool(int(repaired) == 0)
            frame_record["landmark_gate_post"] = {"repaired": int(repaired)}
            try:
                conf_valid_ratio = float(np.mean(confs >= CONFIDENCE_THRESHOLD))
                frame_record["valid"] = bool(conf_valid_ratio >= VALID_FRAME_THRESHOLD)
            except Exception:
                pass

        try:
            _write_confidence_outputs(
                out_root,
                video_id=video_id,
                frames=frames_records,
                metadata=metadata,
                detector_timestamps_ms=detector_timestamps_ms,
                raw_conf=conf_array,
                final_conf=conf_out,
                confidence_threshold=float(CONFIDENCE_THRESHOLD),
                valid_frame_threshold=float(VALID_FRAME_THRESHOLD),
                min_present_conf=0.01,
                write_jsonl=bool(confidence_log_enabled),
                include_full_confidences=bool(confidence_log_full),
            )
        except Exception as exc:
            warnings.append(f"Failed to write confidence logs: {exc}")

        processing_stats = {
            "total_frames": len(frames_records),
            "valid_frames": sum(1 for fr in frames_records if fr["valid"]),
            "avg_confidence": float(np.mean(per_frame_conf_avg)) if per_frame_conf_avg else 0.0,
            "missing_frames_total": int(missing_frames_total),
            "max_missing_streak": int(max_missing_streak),
        }
        if lr_sanity_enabled:
            processing_stats["left_right_sanity"] = {
                "enabled": True,
                "auto_correct": bool(lr_auto_correct),
                "min_confidence": float(lr_min_confidence),
                "min_improvement_px": float(lr_min_improvement_px),
                "swaps_total": int(lr_sanity_swaps_total),
                "swap_frames": int(lr_sanity_swaps_frames),
                "uncertain_total": int(lr_sanity_uncertain_total),
                "uncertain_frames": int(lr_sanity_uncertain_frames),
            }
        if smoothing_report:
            processing_stats["smoothing"] = smoothing_report
        if flow_refiner is not None:
            replacements = int(flow_refiner.stats.replacements)
            swaps = int(flow_refiner.stats.swaps)
            processing_stats["optical_flow_replacements"] = replacements
            processing_stats["optical_flow_swaps"] = swaps
            if replacements:
                warnings.append(f"Optical-flow refinement applied: {replacements} landmark replacements, {swaps} swaps.")
        if calibrated_processor is not None:
            cal_stats = calibrated_processor.get_stats()
            processing_stats["calibrated_post"] = {
                "enabled": True,
                "corrections_made": cal_stats.get("corrections_made", 0),
                "outliers_detected": cal_stats.get("outliers_detected", 0),
            }
            if cal_stats.get("corrections_made", 0) > 0:
                logger.info(
                    "Calibrated post-processing: %d corrections, %d outliers detected",
                    cal_stats["corrections_made"], cal_stats["outliers_detected"]
                )
        if phase_enforcer is not None:
            phase_summary = phase_enforcer.get_phase_summary()
            processing_stats["phase_enforcer"] = {
                "enabled": True,
                "final_phase": phase_summary.get("current_phase", "unknown"),
                "transitions": phase_summary.get("transitions", 0),
                "violations": phase_summary.get("violations", 0),
                "corrections": phase_summary.get("corrections", 0),
            }
            if phase_summary.get("transitions", 0) > 0:
                logger.info(
                    "Phase enforcement: %d transitions, %d violations, %d corrections",
                    phase_summary["transitions"], phase_summary["violations"], phase_summary["corrections"]
                )

        landmark_space = detect_landmark_space(frames_records)
        output_payload = {
            "video_id": video_id,
            "video_metadata": metadata,
            "landmark_space": landmark_space,
            "canonical_space": CANONICAL_SPACE_FRAME_PX,
            "frames": frames_records,
            "processing_stats": processing_stats,
            "warnings": warnings,
            "tracking_settings": {
                "pose_assumed_fps": float(assumed_fps) if assumed_fps and assumed_fps > 0 else None,
                "pose_time_scale": float(time_scale) if time_scale and time_scale > 0 else None,
                "pose_optical_flow": bool(flow_enabled),
                "pose_left_right_sanity": bool(lr_sanity_enabled),
                "pose_left_right_auto_correct": bool(lr_auto_correct),
                "pose_left_right_min_confidence": float(lr_min_confidence),
                "pose_left_right_min_improvement_px": float(lr_min_improvement_px),
            },
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(output_payload, indent=2, allow_nan=False), encoding="utf-8")
        status = "aborted" if self._interrupted else "success"
        return {"status": status, "output_path": str(output_path), "warnings": warnings}
