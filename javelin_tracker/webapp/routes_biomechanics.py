from __future__ import annotations

import json
import math
import os
import shutil
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from flask import g, jsonify, request, send_file

from javelin_tracker import storage
from javelin_tracker.biomechanics import BIOMECHANICS_LOGGER as logger
from javelin_tracker.biomechanics.comparison.reporter import generate_comparison_report
from javelin_tracker.biomechanics.feedback.generator import generate_feedback
from javelin_tracker.biomechanics.metrics.pipeline import MetricsPipeline
from javelin_tracker.biomechanics.pose_landmarks import (
    POSE_LANDMARK_COUNT,
    POSE_LANDMARK_NAMES_BY_INDEX,
    POSE_LANDMARKS,
    SKELETON_EDGES,
    SKELETON_EDGES_IDX,
)

try:  # Optional heavy dependency; used when available.
    from javelin_tracker.biomechanics.pose_estimation import PosePipeline  # type: ignore
except Exception:  # pragma: no cover
    PosePipeline = None  # type: ignore

# Minimal manual joints we accept from users.
MANUAL_JOINTS: tuple[str, ...] = (
    "waist",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
JOINT_TO_LANDMARKS: dict[str, tuple[int, ...]] = {
    "waist": (POSE_LANDMARKS.get("left_hip"), POSE_LANDMARKS.get("right_hip")),
    "left_shoulder": (POSE_LANDMARKS.get("left_shoulder"),),
    "right_shoulder": (POSE_LANDMARKS.get("right_shoulder"),),
    "left_elbow": (POSE_LANDMARKS.get("left_elbow"),),
    "right_elbow": (POSE_LANDMARKS.get("right_elbow"),),
    "left_wrist": (POSE_LANDMARKS.get("left_wrist"),),
    "right_wrist": (POSE_LANDMARKS.get("right_wrist"),),
    "left_knee": (POSE_LANDMARKS.get("left_knee"),),
    "right_knee": (POSE_LANDMARKS.get("right_knee"),),
    "left_ankle": (POSE_LANDMARKS.get("left_ankle"),),
    "right_ankle": (POSE_LANDMARKS.get("right_ankle"),),
}
ALLOWED_LANDMARK_INDICES: tuple[int, ...] = tuple(
    sorted({idx for group in JOINT_TO_LANDMARKS.values() for idx in group if idx is not None})
)

BASE_DIR = Path(__file__).resolve().parents[2]
BIOMECH_DIR = BASE_DIR / "data" / "biomechanics"
VIDEO_DIR = BIOMECH_DIR / "videos"
DB_PATH = BIOMECH_DIR / "biomechanics_jobs.db"
EXECUTOR = ThreadPoolExecutor(max_workers=2)


def _sanitize_landmarks_payload(
    landmarks: object,
    *,
    expected_len: int = 33,
    min_present_conf: float = 0.01,
    allowed_indices: tuple[int, ...] | None = None,
) -> tuple[list[tuple[float, float, float, float]], bool, bool]:
    """Ensure landmarks are JSON-safe (no NaN/Inf) and fixed-length.

    Returns (sanitized_landmarks, pose_present, sane).
    """
    if not isinstance(landmarks, (list, tuple)):
        raw: list[object] = []
    else:
        raw = list(landmarks)

    if len(raw) < expected_len:
        raw = raw + [None] * (expected_len - len(raw))
    elif len(raw) > expected_len:
        raw = raw[:expected_len]

    out: list[tuple[float, float, float, float]] = []
    pose_present = False
    sane = True
    for item in raw:
        x = y = z = c = 0.0
        if isinstance(item, dict):
            try:
                x = float(item.get("x", 0.0))
                y = float(item.get("y", 0.0))
                z = float(item.get("z", 0.0))
                c = float(item.get("visibility", item.get("confidence", item.get("c", 0.0))))
            except Exception:
                x = y = z = c = 0.0
                sane = False
        elif isinstance(item, (list, tuple)) and len(item) >= 4:
            try:
                x, y, z, c = float(item[0]), float(item[1]), float(item[2]), float(item[3])
            except Exception:
                x = y = z = c = 0.0
                sane = False
        else:
            sane = False

        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(c)):
            x = y = z = c = 0.0
            sane = False
        if c < 0.0:
            c = 0.0
        if c > float(min_present_conf):
            pose_present = True
        out.append((float(x), float(y), float(z), float(c)))

    if allowed_indices is not None:
        allowed_set = set(int(i) for i in allowed_indices)
        for idx in range(len(out)):
            if idx not in allowed_set:
                out[idx] = (0.0, 0.0, 0.0, 0.0)
        pose_present = any(out[idx][3] > float(min_present_conf) for idx in allowed_set if idx < len(out))

    return out, bool(pose_present), bool(sane)


def _coerce_manual_landmarks(
    landmarks: object,
    *,
    expected_len: int = 33,
    joint_order: tuple[str, ...] = MANUAL_JOINTS,
) -> list[tuple[float, float, float, float]]:
    """
    Accept a compact list of manual joints (in `joint_order`) and expand to the
    full landmark list used by downstream metrics. Only the required joints are
    populated; all others remain zero.
    """
    raw = list(landmarks) if isinstance(landmarks, (list, tuple)) else []

    full: list[tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 0.0) for _ in range(expected_len)]
    for idx, joint_name in enumerate(joint_order):
        if idx >= len(raw):
            break
        item = raw[idx]
        x = y = z = c = 0.0
        if isinstance(item, dict):
            x = float(item.get("x", 0.0) or 0.0)
            y = float(item.get("y", 0.0) or 0.0)
            z = float(item.get("z", 0.0) or 0.0)
            c = float(item.get("confidence", item.get("c", 1.0)))
        elif isinstance(item, (list, tuple)):
            try:
                x = float(item[0])
                y = float(item[1])
                z = float(item[2]) if len(item) > 2 else 0.0
                c = float(item[3]) if len(item) > 3 else 1.0
            except Exception:
                x = y = z = c = 0.0

        target_indices = JOINT_TO_LANDMARKS.get(joint_name, ())
        for lm_idx in target_indices:
            if lm_idx is None or lm_idx < 0 or lm_idx >= expected_len:
                continue
            full[lm_idx] = (x, y, z, max(0.0, c))
    return full


def _merge_manual_landmarks(
    pose_payload: dict,
    manual_frames: list[dict],
    *,
    expected_len: int = 33,
    joint_order: tuple[str, ...] = MANUAL_JOINTS,
    allowed_indices: tuple[int, ...] = ALLOWED_LANDMARK_INDICES,
) -> dict:
    """Inject user-supplied landmarks into an auto-tracked payload."""
    frames = pose_payload.get("frames") if isinstance(pose_payload, dict) else None
    if not isinstance(frames, list):
        frames = []
    index = {}
    for frame in frames:
        if not isinstance(frame, dict):
            continue
        try:
            idx = int(frame.get("frame_idx"))
        except Exception:
            continue
        index[idx] = frame

    for manual in manual_frames:
        if not isinstance(manual, dict):
            continue
        try:
            idx = int(manual.get("frame_idx"))
        except Exception:
            idx = len(frames)
        ts = manual.get("timestamp_ms")
        landmarks = _coerce_manual_landmarks(
            manual.get("landmarks"),
            expected_len=expected_len,
            joint_order=joint_order,
        )
        target = index.get(idx)
        if target is None:
            target = {
                "frame_idx": idx,
                "timestamp_ms": ts,
                "landmarks": landmarks,
                "pose_present": True,
                "valid": True,
                "landmarks_sane": True,
            }
            frames.append(target)
            index[idx] = target
        else:
            target["landmarks"] = landmarks
            target["pose_present"] = True
            target["valid"] = True
            target["landmarks_sane"] = True
            target["manual_override"] = True
            if ts is not None:
                target["timestamp_ms"] = ts

    # Keep frames ordered by frame_idx when possible.
    try:
        frames.sort(key=lambda f: int(f.get("frame_idx", 0)))
    except Exception:
        pass
    pose_payload["frames"] = frames
    pose_payload["allowed_landmarks"] = list(allowed_indices)
    return pose_payload


def _mask_disallowed_landmarks(payload: dict, allowed_indices: tuple[int, ...] = ALLOWED_LANDMARK_INDICES) -> dict:
    """Zero-out landmarks not in the allowed set for all frames."""
    if not isinstance(payload, dict):
        return payload
    frames = payload.get("frames")
    if not isinstance(frames, list):
        return payload
    allowed = set(int(i) for i in allowed_indices)
    for frame in frames:
        if not isinstance(frame, dict):
            continue
        lms = frame.get("landmarks")
        if not isinstance(lms, list):
            continue
        for idx in range(len(lms)):
            if idx not in allowed:
                lms[idx] = [0.0, 0.0, 0.0, 0.0]
        frame["landmarks"] = lms
        frame["allowed_landmarks"] = list(allowed_indices)
        frame["pose_present"] = any(
            isinstance(lms[i], (list, tuple)) and len(lms[i]) >= 4 and float(lms[i][3]) > 0.01 for i in allowed if i < len(lms)
        )
    payload["frames"] = frames
    payload["allowed_landmarks"] = list(allowed_indices)
    return payload


def _init_db() -> None:
    BIOMECH_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                status TEXT,
                percent REAL,
                error TEXT,
                created_at REAL
            )
            """
        )
        conn.commit()


def _update_job(
    job_id: str, status: str, percent: float = 0.0, error: str | None = None, session_id: str | None = None
) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO jobs (id, session_id, status, percent, error, created_at) VALUES (?, COALESCE(?, (SELECT session_id FROM jobs WHERE id=?)), ?, ?, ?, strftime('%s','now'))",
            (job_id, session_id, job_id, status, percent, error),
        )
        conn.commit()


def _set_job(job_id: str, session_id: str, status: str, percent: float = 0.0, error: str | None = None) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO jobs (id, session_id, status, percent, error, created_at) VALUES (?, ?, ?, ?, ?, strftime('%s','now'))",
            (job_id, session_id, status, percent, error),
        )
        conn.commit()


def _get_job(job_id: str) -> dict | None:
    if not DB_PATH.exists():
        return None
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("SELECT id, session_id, status, percent, error FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            return None
        return {
            "id": row[0],
            "session_id": row[1],
            "status": row[2],
            "percent_complete": float(row[3]),
            "error_message": row[4],
        }


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _webapp_sessions_file(user_id: str) -> Path:
    return BASE_DIR / "data" / "webapp" / "userspace" / str(user_id) / "sessions.json"


def _update_session_biomechanics(
    session_id: str,
    *,
    user_id: str | None,
    patch: dict[str, object],
) -> None:
    if not user_id:
        return
    sessions_file = _webapp_sessions_file(user_id)
    sessions_file.parent.mkdir(parents=True, exist_ok=True)
    storage.update_session_by_id(session_id, patch, sessions_file=sessions_file)


def _try_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _process_video_job(job_id: str, session_id: str, video_path: Path, user_id: str | None = None) -> None:
    metrics_path: Path | None = None
    try:
        # Percent values are used by the frontend progress bar; keep them monotonic and
        # tied to real work where possible.
        POSE_START = 0.0
        POSE_END = 85.0
        QC_END = 88.0
        METRICS_END = 96.0
        REPORT_END = 98.0
        FEEDBACK_END = 99.0

        _update_job(job_id, "processing", POSE_START, session_id=session_id)
        if PosePipeline is None:
            raise RuntimeError("PosePipeline unavailable: install optional pose dependencies (opencv-python, mediapipe).")

        pipeline = PosePipeline()
        last_pose_percent = -1
        last_pose_write = 0.0

        def _pose_progress(done_frames: int, total_frames: int) -> None:
            nonlocal last_pose_percent, last_pose_write
            total = int(total_frames or 0)
            done = int(done_frames or 0)
            if total <= 0:
                return
            frac = float(max(0.0, min(1.0, float(done) / float(total))))
            pct = float(POSE_START + frac * (POSE_END - POSE_START))
            pct_int = int(max(POSE_START, min(POSE_END - 1.0, pct)))
            now = time.monotonic()
            if pct_int <= last_pose_percent and (now - last_pose_write) < 1.0:
                return
            if pct_int > last_pose_percent:
                last_pose_percent = pct_int
                last_pose_write = now
                _update_job(job_id, "processing", float(pct_int), session_id=session_id)

        result = pipeline.process_video(
            video_path,
            video_id=job_id,
            output_dir=VIDEO_DIR,
            progress_callback=_pose_progress,
        )
        if result.get("status") != "success":
            raise RuntimeError(result.get("error") or "Processing failed.")

        _update_job(job_id, "processing", POSE_END, session_id=session_id)

        # Validate quality and attach to output JSON.
        output_path = Path(result["output_path"])
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        payload = _mask_disallowed_landmarks(payload)
        try:
            from javelin_tracker.biomechanics.utils.validation import validate_pose_quality  # type: ignore
        except Exception as exc:
            validate_pose_quality = None  # type: ignore[assignment]
            logger.warning("validate_pose_quality unavailable; skipping QC scoring: %s", exc)

        if validate_pose_quality is not None:
            quality = validate_pose_quality(payload.get("frames", []), payload.get("video_metadata", {}))
        else:
            quality = None
        payload["quality"] = quality
        payload["session_id"] = session_id
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        _update_job(job_id, "processing", QC_END, session_id=session_id)

        # Step 21: compute biomechanics metrics bundle for the session.
        metrics_pipeline = MetricsPipeline(log=logger)
        def _metrics_progress(frac: float) -> None:
            frac_f = float(frac) if frac is not None else 0.0
            frac_f = float(max(0.0, min(1.0, frac_f)))
            pct = float(QC_END + frac_f * (METRICS_END - QC_END))
            _update_job(job_id, "processing", float(min(METRICS_END - 1.0, pct)), session_id=session_id)

        metrics_result = metrics_pipeline.compute_metrics(
            payload,
            output_dir=BIOMECH_DIR / "sessions",
            progress_callback=_metrics_progress,
        )
        raw_metrics_path = metrics_result.get("output_path")
        if isinstance(raw_metrics_path, str) and raw_metrics_path.strip():
            metrics_path = Path(raw_metrics_path)
        else:
            metrics_path = None

        _update_job(job_id, "processing", METRICS_END, session_id=session_id)

        # Optional: comparison + feedback when an elite reference exists.
        report_payload: dict[str, object] | None = None
        feedback_payload: list[dict[str, object]] | None = None
        elite_profile = BASE_DIR / "data" / "biomechanics" / "elite_database" / "reference_profile_overall.json"
        if elite_profile.exists() and elite_profile.stat().st_size > 2:
            try:
                report_payload = generate_comparison_report(payload, elite_profile, athlete_id=str(session_id), style="overall")
                if metrics_path is not None:
                    _try_write_json(metrics_path.with_name("comparison_report.json"), report_payload)
                _update_job(job_id, "processing", REPORT_END, session_id=session_id)
            except Exception as exc:
                logger.warning("Comparison report skipped for session %s: %s", session_id, exc)

            if report_payload is not None:
                try:
                    rules_path = BASE_DIR / "config" / "feedback_rules.json"
                    feedback_payload = generate_feedback(report_payload, metrics_path, rules_path)
                    if metrics_path is not None:
                        _try_write_json(metrics_path.with_name("feedback.json"), feedback_payload)
                    _update_job(job_id, "processing", FEEDBACK_END, session_id=session_id)
                except Exception as exc:
                    logger.warning("Feedback generation skipped for session %s: %s", session_id, exc)

        if metrics_path is not None and metrics_path.exists():
            try:
                relative_metrics_path = str(metrics_path.relative_to(BASE_DIR))
            except Exception:
                relative_metrics_path = str(metrics_path)
        else:
            relative_metrics_path = None

        _update_session_biomechanics(
            session_id,
            user_id=user_id,
            patch={
                "video_id": job_id,
                "biomechanics_analysis_id": job_id,
                "biomechanics_status": "complete",
                "biomechanics_timestamp": _now_iso(),
                "biomechanics_result_path": relative_metrics_path,
            },
        )

        _update_job(job_id, "complete", 100.0, session_id=session_id)
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Processing job %s failed: %s", job_id, exc)
        _update_job(job_id, "error", 0.0, error=str(exc), session_id=session_id)
        try:
            _update_session_biomechanics(
                session_id,
                user_id=user_id,
                patch={
                    "video_id": job_id,
                    "biomechanics_analysis_id": job_id,
                    "biomechanics_status": "failed",
                    "biomechanics_timestamp": _now_iso(),
                    "biomechanics_result_path": None,
                },
            )
        except Exception:
            logger.debug("Failed to persist session biomechanics status for %s", session_id)


def _process_manual_job(
    job_id: str,
    session_id: str,
    pose_payload: dict,
    user_id: str | None = None,
) -> None:
    """
    Run ML tracking and then inject user-supplied landmarks to stabilise/override.
    Falls back to manual-only metrics if pose deps are unavailable.
    """
    metrics_path: Path | None = None
    try:
        POSE_END = 45.0
        METRICS_END = 94.0
        REPORT_END = 98.0
        FEEDBACK_END = 99.0

        _update_job(job_id, "processing", 10.0, session_id=session_id)

        manual_frames = pose_payload.get("frames") if isinstance(pose_payload, dict) else []
        if not isinstance(manual_frames, list):
            manual_frames = []
        joint_order = tuple(pose_payload.get("manual_joint_order") or MANUAL_JOINTS)
        joint_order = tuple(name for name in joint_order if name in JOINT_TO_LANDMARKS) or MANUAL_JOINTS

        auto_payload = None
        video_path = VIDEO_DIR / session_id / "raw.mp4"
        if PosePipeline is not None and video_path.exists():
            try:
                pipeline = PosePipeline()

                def _pose_progress(done_frames: int, total_frames: int) -> None:
                    total = int(total_frames or 0)
                    done = int(done_frames or 0)
                    if total <= 0:
                        return
                    frac = float(max(0.0, min(1.0, float(done) / float(total))))
                    pct = float(10.0 + frac * (POSE_END - 10.0))
                    _update_job(job_id, "processing", float(min(POSE_END - 1.0, pct)), session_id=session_id)

                result = pipeline.process_video(
                    video_path,
                    video_id=job_id,
                    output_dir=VIDEO_DIR,
                    progress_callback=_pose_progress,
                )
                if result.get("status") == "success":
                    output_path = Path(result["output_path"])
                    auto_payload = json.loads(output_path.read_text(encoding="utf-8"))
                    _update_job(job_id, "processing", POSE_END, session_id=session_id)
                else:
                    logger.warning("PosePipeline reported failure for manual job %s: %s", job_id, result)
            except Exception as exc:
                logger.warning("PosePipeline unavailable during manual job %s; falling back to manual markers: %s", job_id, exc)

        if auto_payload is None:
            # Fallback: start from manual payload (still add metadata defaults).
            auto_payload = {
                "video_id": job_id,
                "video_metadata": pose_payload.get("video_metadata", {}),
                "frames": [],
            }

        merged_payload = _merge_manual_landmarks(auto_payload, manual_frames, joint_order=joint_order)
        merged_payload = _mask_disallowed_landmarks(merged_payload, allowed_indices=ALLOWED_LANDMARK_INDICES)
        if "video_metadata" not in merged_payload:
            merged_payload["video_metadata"] = pose_payload.get("video_metadata", {})

        pose_dir = VIDEO_DIR / str(job_id)
        pose_dir.mkdir(parents=True, exist_ok=True)
        pose_path = pose_dir / "pose_data.json"
        merged_payload["video_id"] = job_id
        pose_path.write_text(json.dumps(merged_payload, indent=2), encoding="utf-8")

        metrics_pipeline = MetricsPipeline(log=logger)

        def _metrics_progress(frac: float) -> None:
            frac_f = float(frac) if frac is not None else 0.0
            frac_f = float(max(0.0, min(1.0, frac_f)))
            pct = 10.0 + frac_f * (METRICS_END - 10.0)
            _update_job(job_id, "processing", float(min(METRICS_END - 1.0, pct)), session_id=session_id)

        metrics_result = metrics_pipeline.compute_metrics(
            pose_payload,
            output_dir=BIOMECH_DIR / "sessions",
            progress_callback=_metrics_progress,
        )
        raw_metrics_path = metrics_result.get("output_path")
        if isinstance(raw_metrics_path, str) and raw_metrics_path.strip():
            metrics_path = Path(raw_metrics_path)

        _update_job(job_id, "processing", METRICS_END, session_id=session_id)

        report_payload: dict[str, object] | None = None
        feedback_payload: list[dict[str, object]] | None = None
        elite_profile = BASE_DIR / "data" / "biomechanics" / "elite_database" / "reference_profile_overall.json"
        if elite_profile.exists() and elite_profile.stat().st_size > 2:
            try:
                report_payload = generate_comparison_report(pose_payload, elite_profile, athlete_id=str(session_id), style="overall")
                if metrics_path is not None:
                    _try_write_json(metrics_path.with_name("comparison_report.json"), report_payload)
                _update_job(job_id, "processing", REPORT_END, session_id=session_id)
            except Exception as exc:
                logger.warning("Comparison report skipped for session %s: %s", session_id, exc)

            if report_payload is not None:
                try:
                    rules_path = BASE_DIR / "config" / "feedback_rules.json"
                    feedback_payload = generate_feedback(report_payload, metrics_path, rules_path)
                    if metrics_path is not None:
                        _try_write_json(metrics_path.with_name("feedback.json"), feedback_payload)
                    _update_job(job_id, "processing", FEEDBACK_END, session_id=session_id)
                except Exception as exc:
                    logger.warning("Feedback generation skipped for session %s: %s", session_id, exc)

        if metrics_path is not None and metrics_path.exists():
            try:
                relative_metrics_path = str(metrics_path.relative_to(BASE_DIR))
            except Exception:
                relative_metrics_path = str(metrics_path)
        else:
            relative_metrics_path = None

        _update_session_biomechanics(
            session_id,
            user_id=user_id,
            patch={
                "video_id": job_id,
                "biomechanics_analysis_id": job_id,
                "biomechanics_status": "complete",
                "biomechanics_timestamp": _now_iso(),
                "biomechanics_result_path": relative_metrics_path,
            },
        )
        _update_job(job_id, "complete", 100.0, session_id=session_id)
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Manual processing job %s failed: %s", job_id, exc)
        _update_job(job_id, "error", 0.0, error=str(exc), session_id=session_id)
        try:
            _update_session_biomechanics(
                session_id,
                user_id=user_id,
                patch={
                    "video_id": job_id,
                    "biomechanics_analysis_id": job_id,
                    "biomechanics_status": "failed",
                    "biomechanics_timestamp": _now_iso(),
                    "biomechanics_result_path": None,
                },
            )
        except Exception:
            logger.debug("Failed to persist session biomechanics status for %s", session_id)


def register_biomechanics_api(app) -> None:
    _init_db()

    @app.get("/frontend/BiomechanicsViewer.jsx")
    def biomechanics_viewer_frontend():
        """Serve the runtime React biomechanics viewer (no build step required)."""
        jsx_path = Path(__file__).resolve().parent / "frontend" / "BiomechanicsViewer.jsx"
        if not jsx_path.exists():
            return jsonify({"error": "Frontend asset not found"}), 404
        return send_file(jsx_path, mimetype="text/plain", conditional=True)

    @app.get("/api/biomechanics/pose-landmarks")
    def biomechanics_pose_landmarks():
        """Expose the canonical pose landmark mapping to the frontend.

        This prevents duplicated landmark index tables across Python/JS and
        keeps the overlay in sync with the backend pose model.
        """
        allowed_set = set(ALLOWED_LANDMARK_INDICES)
        minimal_edges = [
            [int(a), int(b)]
            for (a, b) in SKELETON_EDGES_IDX
            if int(a) in allowed_set and int(b) in allowed_set
        ]
        return (
            jsonify(
                {
                    "pose_landmark_count": int(POSE_LANDMARK_COUNT),
                    "name_to_index": dict(POSE_LANDMARKS),
                    "names_by_index": list(POSE_LANDMARK_NAMES_BY_INDEX),
                    "skeleton_edges": [list(pair) for pair in SKELETON_EDGES if POSE_LANDMARKS.get(pair[0]) in allowed_set and POSE_LANDMARKS.get(pair[1]) in allowed_set],
                    "skeleton_edges_idx": minimal_edges,
                    "allowed_landmark_indices": list(ALLOWED_LANDMARK_INDICES),
                    "manual_joint_order": list(MANUAL_JOINTS),
                }
            ),
            200,
        )

    @app.get("/api/sessions/<session_id>/biomechanics")
    def get_session_biomechanics(session_id: str):
        user = getattr(g, "user", None)
        user_id = str(user.get("id")) if isinstance(user, dict) and user.get("id") else None
        sessions_file = _webapp_sessions_file(user_id) if user_id else None
        session = storage.get_session_by_id(session_id, sessions_file=sessions_file)
        if session is None:
            return jsonify({"error": "Session not found"}), 404

        status = str(session.get("biomechanics_status") or "").strip().lower()
        job_id = session.get("biomechanics_analysis_id") or session.get("video_id")

        if status in {"manual_pending"}:
            return (
                jsonify(
                    {
                        "job_id": str(job_id) if job_id else None,
                        "status": "manual_pending",
                        "percent_complete": 0.0,
                        "message": "Awaiting manual landmarks.",
                    }
                ),
                202,
            )

        if status in {"queued", "pending", "processing"}:
            job = _get_job(str(job_id)) if job_id else None
            if job:
                return (
                    jsonify(
                        {
                            "job_id": job.get("id"),
                            "status": job["status"],
                            "percent_complete": job["percent_complete"],
                            "error_message": job.get("error_message"),
                        }
                    ),
                    202,
                )
            return jsonify({"job_id": str(job_id) if job_id else None, "status": status, "percent_complete": 0.0, "error_message": None}), 202

        if status == "complete":
            bundle = storage.get_session_biomechanics(session_id, sessions_file=sessions_file) or {}
            metrics = bundle.get("metrics")
            if not isinstance(metrics, dict):
                return jsonify({"error": "Biomechanics results missing"}), 404
            return (
                jsonify(
                    {
                        "metrics": metrics,
                        "comparison": bundle.get("comparison_report"),
                        "feedback": bundle.get("feedback"),
                    }
                ),
                200,
            )

        # Not analyzed (or failed without cached results).
        if status in {"failed", "error"}:
            job = _get_job(str(job_id)) if job_id else None
            return (
                jsonify(
                    {
                        "error": "Biomechanics analysis failed",
                        "status": status,
                        "error_message": job.get("error_message") if job else None,
                    }
                ),
                404,
            )

        return jsonify({"error": "Biomechanics not analyzed"}), 404

    @app.post("/api/sessions/<session_id>/upload-video")
    def upload_video(session_id: str):
        file = request.files.get("file")
        if not file:
            return jsonify({"error": "No file provided."}), 400

        filename = file.filename or ""
        if not filename.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
            return jsonify({"error": "Unsupported file type."}), 400

        file.seek(0, os.SEEK_END)
        size = file.tell()
        file.seek(0)
        if size > 100 * 1024 * 1024:
            return jsonify({"error": "File too large (max 100MB)."}), 400

        session_dir = VIDEO_DIR / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        target = session_dir / "raw.mp4"
        try:
            file.save(target)
        except OSError as exc:
            logger.error("Failed to save video: %s", exc)
            return jsonify({"error": "Failed to save video to disk."}), 500

        # Cleanup if disk issues (basic check).
        if not target.exists() or target.stat().st_size == 0:
            try:
                target.unlink(missing_ok=True)
            except Exception:
                pass
            return jsonify({"error": "File could not be saved."}), 500

        job_id = uuid.uuid4().hex[:16]
        _set_job(job_id, session_id, "queued", 0.0)

        user = getattr(g, "user", None)
        user_id = str(user.get("id")) if isinstance(user, dict) and user.get("id") else None
        manual_mode_raw = request.args.get("mode") or request.form.get("mode") or request.args.get("manual")
        manual_mode = str(manual_mode_raw or "").strip().lower() in {"1", "true", "yes", "manual", "manual_markers"}

        biomech_status = "manual_pending" if manual_mode else "pending"

        if user_id:
            try:
                _update_session_biomechanics(
                    session_id,
                    user_id=user_id,
                    patch={
                        "video_id": job_id,
                        "biomechanics_analysis_id": job_id,
                        "biomechanics_status": biomech_status,
                        "biomechanics_timestamp": None,
                        "biomechanics_result_path": None,
                    },
                )
            except Exception:
                logger.debug("Failed to mark session %s biomechanics as pending.", session_id)

        if manual_mode:
            _update_job(job_id, "manual_pending", 0.0, session_id=session_id)
            return jsonify(
                {
                    "status": "manual_pending",
                    "video_id": job_id,
                    "session_id": session_id,
                    "message": "Upload received. Awaiting manual landmarks.",
                }
            )

        if user_id:
            EXECUTOR.submit(_process_video_job, job_id, session_id, target, user_id)
        else:
            EXECUTOR.submit(_process_video_job, job_id, session_id, target)

        return jsonify(
            {
                "status": "processing",
                "video_id": job_id,
                "session_id": session_id,
                "estimated_time_seconds": 30,
            }
        )

    @app.get("/api/sessions/<session_id>/biomechanics/progress")
    def biomechanics_progress(session_id: str):
        job_id = request.args.get("video_id") or request.args.get("job_id")
        if not job_id:
            user = getattr(g, "user", None)
            user_id = str(user.get("id")) if isinstance(user, dict) and user.get("id") else None
            sessions_file = _webapp_sessions_file(user_id) if user_id else None
            session = storage.get_session_by_id(session_id, sessions_file=sessions_file)
            if session is None:
                return jsonify({"error": "Session not found"}), 404
            job_id = session.get("biomechanics_analysis_id") or session.get("video_id")
        if not job_id:
            return jsonify({"error": "No biomechanics job found for session"}), 404

        job = _get_job(str(job_id))
        if not job or job.get("session_id") not in (session_id, "", None):
            return jsonify({"error": "Job not found"}), 404

        http_status = 202 if job["status"] in {"queued", "processing", "manual_pending"} else 200
        return (
            jsonify(
                {
                    "job_id": str(job_id),
                    "status": job["status"],
                    "percent_complete": job["percent_complete"],
                    "error_message": job.get("error_message"),
                }
            ),
            http_status,
        )

    @app.post("/api/sessions/<session_id>/biomechanics/manual-landmarks")
    def biomechanics_manual_landmarks(session_id: str):
        user = getattr(g, "user", None)
        user_id = str(user.get("id")) if isinstance(user, dict) and user.get("id") else None
        if not user_id:
            return jsonify({"error": "Login required"}), 400

        sessions_file = _webapp_sessions_file(user_id)
        session = storage.get_session_by_id(session_id, sessions_file=sessions_file)
        if session is None:
            return jsonify({"error": "Session not found"}), 404

        payload = request.get_json(force=True, silent=True) or {}
        frames_raw = payload.get("frames") or []
        if not isinstance(frames_raw, list) or not frames_raw:
            return jsonify({"error": "frames array is required"}), 400

        video_meta = payload.get("video_metadata") or {}
        width = float(video_meta.get("width") or 0) if video_meta else 0.0
        height = float(video_meta.get("height") or 0) if video_meta else 0.0
        fps = float(video_meta.get("fps") or 30.0)

        sanitized_frames: list[dict] = []
        for frame in frames_raw:
            if not isinstance(frame, dict):
                continue
            landmarks = _coerce_manual_landmarks(frame.get("landmarks"))
            ts_ms = frame.get("timestamp_ms")
            frame_idx = frame.get("frame_idx")
            try:
                ts_ms = float(ts_ms) if ts_ms is not None else None
            except Exception:
                ts_ms = None
            try:
                frame_idx = int(frame_idx) if frame_idx is not None else None
            except Exception:
                frame_idx = None
            sanitized_frames.append(
                {
                    "frame_idx": frame_idx if frame_idx is not None else len(sanitized_frames),
                    "timestamp_ms": ts_ms,
                    "landmarks": landmarks,
                    "pose_present": True,
                    "valid": True,
                    "landmarks_sane": True,
                }
            )

        if not sanitized_frames:
            return jsonify({"error": "No usable frames provided"}), 400

        job_id = session.get("biomechanics_analysis_id") or session.get("video_id") or uuid.uuid4().hex[:16]
        _set_job(job_id, session_id, "processing", 0.0)

        pose_payload = {
            "video_id": job_id,
            "video_metadata": {
                "width": width,
                "height": height,
                "fps": fps,
            },
            "frames": sanitized_frames,
            "landmark_space": "pixel_normalized",
        }

        EXECUTOR.submit(_process_manual_job, job_id, session_id, pose_payload, user_id)

        storage.update_session_by_id(
            session_id,
            {
                "video_id": job_id,
                "biomechanics_analysis_id": job_id,
                "biomechanics_status": "processing",
                "biomechanics_timestamp": None,
                "biomechanics_result_path": None,
            },
            sessions_file=sessions_file,
        )

        return jsonify({"status": "processing", "job_id": job_id, "session_id": session_id}), 202

    @app.post("/api/sessions/<session_id>/biomechanics/rerun")
    def biomechanics_rerun(session_id: str):
        user = getattr(g, "user", None)
        user_id = str(user.get("id")) if isinstance(user, dict) and user.get("id") else None
        if not user_id:
            return jsonify({"error": "Login required"}), 400

        sessions_file = _webapp_sessions_file(user_id)
        session = storage.get_session_by_id(session_id, sessions_file=sessions_file)
        if session is None:
            return jsonify({"error": "Session not found"}), 404

        raw_video = VIDEO_DIR / session_id / "raw.mp4"
        if not raw_video.exists():
            return jsonify({"error": "No uploaded video found for session"}), 404

        # Delete cached results (metrics + derived artifacts).
        metrics_dir = BIOMECH_DIR / "sessions" / session_id
        if metrics_dir.exists():
            shutil.rmtree(metrics_dir, ignore_errors=True)

        existing_metrics_path = session.get("biomechanics_result_path")
        if isinstance(existing_metrics_path, str) and existing_metrics_path.strip():
            try:
                candidate = Path(existing_metrics_path.strip())
                if not candidate.is_absolute():
                    candidate = BASE_DIR / candidate
                if candidate.exists():
                    shutil.rmtree(candidate.parent, ignore_errors=True)
            except Exception:
                logger.debug("Failed to remove cached metrics path for session %s", session_id)

        # Delete old pose output dir (best-effort).
        prior_job_id = session.get("biomechanics_analysis_id") or session.get("video_id")
        if prior_job_id:
            try:
                prior_dir = VIDEO_DIR / str(prior_job_id)
                if prior_dir.exists() and prior_dir.is_dir():
                    shutil.rmtree(prior_dir, ignore_errors=True)
            except Exception:
                logger.debug("Failed to remove cached pose output for session %s", session_id)

        job_id = uuid.uuid4().hex[:16]
        _set_job(job_id, session_id, "queued", 0.0)
        storage.update_session_by_id(
            session_id,
            {
                "video_id": job_id,
                "biomechanics_analysis_id": job_id,
                "biomechanics_status": "pending",
                "biomechanics_timestamp": None,
                "biomechanics_result_path": None,
            },
            sessions_file=sessions_file,
        )

        EXECUTOR.submit(_process_video_job, job_id, session_id, raw_video, user_id)
        return jsonify({"status": "processing", "session_id": session_id, "video_id": job_id}), 202

    @app.get("/api/sessions/<session_id>/biomechanics/video")
    def biomechanics_video(session_id: str):
        video_path = VIDEO_DIR / session_id / "raw.mp4"
        if not video_path.exists():
            return jsonify({"error": "Video not found"}), 404
        return send_file(video_path, mimetype="video/mp4", conditional=True)

    @app.get("/api/sessions/<session_id>/biomechanics/pose")
    def biomechanics_pose(session_id: str):
        user = getattr(g, "user", None)
        user_id = str(user.get("id")) if isinstance(user, dict) and user.get("id") else None
        sessions_file = _webapp_sessions_file(user_id) if user_id else None
        session = storage.get_session_by_id(session_id, sessions_file=sessions_file)
        if session is None:
            return jsonify({"error": "Session not found"}), 404

        job_id = session.get("biomechanics_analysis_id") or session.get("video_id")
        if not job_id:
            return jsonify({"error": "No biomechanics job found for session"}), 404

        pose_path = VIDEO_DIR / str(job_id) / "pose_data.json"
        if not pose_path.exists():
            return jsonify({"error": "Pose data not found"}), 404

        stride_raw = request.args.get("stride", "1")
        try:
            stride = int(stride_raw)
        except Exception:
            return jsonify({"error": "stride must be an integer"}), 400
        if stride < 1:
            return jsonify({"error": "stride must be >= 1"}), 400

        try:
            payload = json.loads(pose_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.error("Failed to load pose payload for session=%s: %s", session_id, exc)
            return jsonify({"error": "Pose data is invalid"}), 400

        frames = payload.get("frames", [])
        if isinstance(frames, list) and stride > 1:
            frames = frames[::stride]

        # Return a slim payload for UI consumption.
        slim_frames = []
        if isinstance(frames, list):
            for frame in frames:
                if not isinstance(frame, dict):
                    continue
                frame_idx = frame.get("frame_idx")
                try:
                    frame_idx_int: int | None = int(frame_idx) if frame_idx is not None else None
                except Exception:
                    frame_idx_int = None
                ts_raw = frame.get("timestamp_ms")
                ts_ms: float | None
                try:
                    ts_ms = float(ts_raw) if ts_raw is not None else None
                except Exception:
                    ts_ms = None
                if ts_ms is not None and not math.isfinite(ts_ms):
                    ts_ms = None

                landmarks_raw = frame.get("landmarks")
                landmarks_slim, pose_present, sane = _sanitize_landmarks_payload(
                    landmarks_raw,
                    allowed_indices=ALLOWED_LANDMARK_INDICES,
                )
                frame_pose_present = frame.get("pose_present")
                if frame_pose_present is None:
                    frame_pose_present = pose_present
                frame_sane = frame.get("landmarks_sane")
                if frame_sane is None:
                    frame_sane = sane
                slim = {
                    "frame_idx": frame_idx_int if frame_idx_int is not None else frame_idx,
                    "landmarks": landmarks_slim,
                    "valid": frame.get("valid", True),
                    "pose_present": bool(frame_pose_present),
                    "landmarks_sane": bool(frame_sane),
                }
                geom = frame.get("geometry")
                if isinstance(geom, dict):
                    slim["geometry"] = geom
                # Only include timestamp when it is finite; otherwise the UI will
                # fall back to fps-based frame selection.
                if ts_ms is not None:
                    slim["timestamp_ms"] = ts_ms
                slim_frames.append(slim)

        return (
            jsonify(
                {
                    "video_id": payload.get("video_id"),
                    "video_metadata": payload.get("video_metadata", {}),
                    "landmark_space": payload.get("landmark_space"),
                    "canonical_space": payload.get("canonical_space"),
                    "frames": slim_frames,
                    "stride": stride,
                }
            ),
            200,
        )

    @app.get("/api/sessions/<session_id>/biomechanics/confidence-report")
    def biomechanics_confidence_report(session_id: str):
        user = getattr(g, "user", None)
        user_id = str(user.get("id")) if isinstance(user, dict) and user.get("id") else None
        sessions_file = _webapp_sessions_file(user_id) if user_id else None
        session = storage.get_session_by_id(session_id, sessions_file=sessions_file)
        if session is None:
            return jsonify({"error": "Session not found"}), 404

        job_id = session.get("biomechanics_analysis_id") or session.get("video_id")
        if not job_id:
            return jsonify({"error": "No biomechanics job found for session"}), 404

        report_path = VIDEO_DIR / str(job_id) / "confidence_report.json"
        if not report_path.exists():
            return jsonify({"error": "Confidence report not found"}), 404

        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.error("Failed to load confidence report for session=%s: %s", session_id, exc)
            return jsonify({"error": "Confidence report is invalid"}), 400

        return jsonify(payload), 200

    @app.get("/api/sessions/<session_id>/biomechanics/confidence-log")
    def biomechanics_confidence_log(session_id: str):
        user = getattr(g, "user", None)
        user_id = str(user.get("id")) if isinstance(user, dict) and user.get("id") else None
        sessions_file = _webapp_sessions_file(user_id) if user_id else None
        session = storage.get_session_by_id(session_id, sessions_file=sessions_file)
        if session is None:
            return jsonify({"error": "Session not found"}), 404

        job_id = session.get("biomechanics_analysis_id") or session.get("video_id")
        if not job_id:
            return jsonify({"error": "No biomechanics job found for session"}), 404

        log_path = VIDEO_DIR / str(job_id) / "confidence_log.jsonl"
        if not log_path.exists():
            return jsonify({"error": "Confidence log not found"}), 404

        return send_file(log_path, mimetype="application/x-ndjson", conditional=True)

    @app.get("/api/elite-db/reference/<style>")
    def elite_reference(style: str):
        style_norm = (style or "").strip().lower().replace(" ", "_")
        if style_norm in {"", "default", "all"}:
            return jsonify({"error": "style is required"}), 400
        if style_norm in {"overall", "global"}:
            filename = "reference_profile_overall.json"
        else:
            filename = f"reference_profile_{style_norm}.json"
        path = BASE_DIR / "data" / "biomechanics" / "elite_database" / filename
        if not path.exists():
            return jsonify({"error": "Reference profile not found"}), 404
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.error("Failed to load elite reference %s: %s", path, exc)
            return jsonify({"error": "Reference profile is invalid"}), 400
        return jsonify(payload), 200

    @app.post("/api/elite-db/set-style/<path:athlete>")
    def set_athlete_style(athlete: str):
        user = getattr(g, "user", None)
        if not isinstance(user, dict) or not user.get("id"):
            return jsonify({"error": "Login required"}), 400

        payload = request.get_json(force=True) or {}
        style = payload.get("throwing_style", payload.get("style"))
        style_text = str(style).strip() if style is not None else ""
        if not style_text:
            return jsonify({"error": "throwing_style is required"}), 400

        athlete_name = (athlete or "").strip()
        if not athlete_name:
            return jsonify({"error": "athlete is required"}), 400

        with storage.open_database() as conn:
            row = conn.execute(
                "SELECT id, name FROM Athletes WHERE lower(name) = lower(?) LIMIT 1",
                (athlete_name,),
            ).fetchone()
            if not row:
                return jsonify({"error": "Athlete not found"}), 404
            athlete_id, canonical_name = int(row[0]), str(row[1])
            conn.execute(
                "UPDATE Athletes SET throwing_style = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (style_text, athlete_id),
            )
            conn.commit()

        logger.info("Set throwing_style=%s for athlete=%s (%s)", style_text, canonical_name, athlete_id)
        return jsonify({"athlete_id": athlete_id, "athlete": canonical_name, "throwing_style": style_text}), 200
