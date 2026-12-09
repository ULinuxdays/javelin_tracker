from __future__ import annotations

import json
import math
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from flask import g, jsonify, request, send_file

from javelin_tracker import artifacts, firestore, storage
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

    try:
        from javelin_tracker.biomechanics.pose_estimation.pose_detector import (
            landmarks_collapse_to_corner,
        )

        if pose_present and landmarks_collapse_to_corner(out, min_conf=float(min_present_conf)):
            pose_present = False
            out = [(0.0, 0.0, 0.0, 0.0) for _ in range(expected_len)]
    except Exception:
        pass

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
        try:
            if isinstance(item, dict):
                x = float(item["x"])
                y = float(item["y"])
                z = float(item.get("z", 0.0))
                c = float(item.get("confidence", item.get("c", 1.0)))
            elif isinstance(item, (list, tuple)):
                x = float(item[0])
                y = float(item[1])
                z = float(item[2]) if len(item) > 2 else 0.0
                c = float(item[3]) if len(item) > 3 else 1.0
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if not all(math.isfinite(number) for number in (x, y, z, c)):
            continue

        target_indices = JOINT_TO_LANDMARKS.get(joint_name, ())
        for lm_idx in target_indices:
            if lm_idx is None or lm_idx < 0 or lm_idx >= expected_len:
                continue
            full[lm_idx] = (x, y, z, max(0.0, c))
    return full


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


def _update_job(
    job_id: str, status: str, percent: float = 0.0, error: str | None = None, session_id: str | None = None
) -> None:
    if session_id is None:
        existing = _get_job(job_id)
        session_id = existing.get("session_id") if existing else None
    _set_job(job_id, session_id, status, percent, error)


def _set_job(job_id: str, session_id: str | None, status: str, percent: float = 0.0, error: str | None = None) -> None:
    firestore.get_store().set(f"biomechanicsJobs/{job_id}", {
        "id": job_id, "session_id": session_id, "status": status,
        "percent_complete": float(percent), "error_message": error, "updated_at": _now_iso(),
    })


def _get_job(job_id: str) -> dict | None:
    return firestore.get_store().get(f"biomechanicsJobs/{job_id}")


def _publish_analysis(job_id: str, pose_path: Path, metrics_path: Path) -> str:
    for path in (
        pose_path,
        pose_path.with_name("confidence_report.json"),
        pose_path.with_name("confidence_log.jsonl"),
        metrics_path,
        metrics_path.with_name("comparison_report.json"),
        metrics_path.with_name("feedback.json"),
    ):
        if path.is_file():
            artifacts.save(f"analysis/{job_id}/{path.name}", path)
    return f"firestore:analysis/{job_id}/metrics.json"


def _restore_analysis(session: dict, path: Path) -> bool:
    result_path = session.get("biomechanics_result_path") or ""
    if result_path.startswith("firestore:"):
        job_id = session.get("biomechanics_analysis_id") or session.get("video_id")
        return path.is_file() or artifacts.materialize(f"analysis/{job_id}/{path.name}", path)
    return path.is_file()


def _video_source(session: dict, session_id: str) -> Path | None:
    name = session.get("video_artifact")
    if name:
        key = Path(name).parent.name
        path = VIDEO_DIR / key / "raw.mp4"
        return path if path.is_file() or artifacts.materialize(name, path) else None
    legacy = VIDEO_DIR / session_id / "raw.mp4"
    return legacy if legacy.is_file() else None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _webapp_sessions_file(user_id: str) -> Path:
    return BASE_DIR / "data" / "webapp" / "userspace" / str(user_id) / "sessions.json"


def _update_session_biomechanics(
    session_id: str,
    *,
    sessions_file: Path | None,
    patch: dict[str, object],
    expected_job_id: str | None = None,
) -> None:
    if sessions_file is not None:
        storage.update_session_by_id(
            session_id, patch, sessions_file=sessions_file, expected_job_id=expected_job_id,
        )


def _try_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _process_video_job(
    job_id: str, session_id: str, video_path: Path, sessions_file: Path | None = None,
) -> None:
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
            output_dir=BIOMECH_DIR / "sessions" / job_id,
            progress_callback=_metrics_progress,
        )
        raw_metrics_path = metrics_result.get("output_path")
        metrics_path = Path(raw_metrics_path) if raw_metrics_path else None
        if not metrics_path or not metrics_path.is_file():
            raise RuntimeError("Analysis did not produce a metrics file.")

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

        relative_metrics_path = _publish_analysis(job_id, output_path, metrics_path)

        _update_session_biomechanics(
            session_id,
            sessions_file=sessions_file,
            expected_job_id=job_id,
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
                sessions_file=sessions_file,
                expected_job_id=job_id,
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
    sessions_file: Path | None = None,
) -> None:
    """Compute metrics from the frames the coach marked."""
    metrics_path: Path | None = None
    try:
        METRICS_END = 94.0
        REPORT_END = 98.0
        FEEDBACK_END = 99.0

        _update_job(job_id, "processing", 10.0, session_id=session_id)

        pose_path = VIDEO_DIR / job_id / "pose_data.json"
        _try_write_json(pose_path, pose_payload)

        metrics_pipeline = MetricsPipeline(log=logger)

        def _metrics_progress(frac: float) -> None:
            frac_f = float(frac) if frac is not None else 0.0
            frac_f = float(max(0.0, min(1.0, frac_f)))
            pct = 10.0 + frac_f * (METRICS_END - 10.0)
            _update_job(job_id, "processing", float(min(METRICS_END - 1.0, pct)), session_id=session_id)

        metrics_result = metrics_pipeline.compute_metrics(
            pose_payload,
            output_dir=BIOMECH_DIR / "sessions" / job_id,
            progress_callback=_metrics_progress,
        )
        raw_metrics_path = metrics_result.get("output_path")
        metrics_path = Path(raw_metrics_path) if raw_metrics_path else None
        if not metrics_path or not metrics_path.is_file():
            raise RuntimeError("Analysis did not produce a metrics file.")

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

        relative_metrics_path = _publish_analysis(job_id, pose_path, metrics_path)

        _update_session_biomechanics(
            session_id,
            sessions_file=sessions_file,
            expected_job_id=job_id,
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
                sessions_file=sessions_file,
                expected_job_id=job_id,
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


def register_biomechanics_api(app, *, visible_session=None, workspace_dir=None) -> None:

    if visible_session is not None:
        session_endpoints = {
            "get_session_biomechanics", "upload_video", "biomechanics_progress",
            "biomechanics_manual_landmarks", "biomechanics_rerun", "biomechanics_video",
            "biomechanics_pose", "biomechanics_confidence_report", "biomechanics_confidence_log",
        }

        @app.before_request
        def check_biomechanics_access():
            if request.endpoint not in session_endpoints | {"set_athlete_style"}:
                return None
            user = getattr(g, "user", None)
            if not user:
                return jsonify({"error": "Login required"}), 401
            if request.method == "POST" and user.get("role") == "player":
                return jsonify({"error": "Coach access required"}), 403
            if request.endpoint == "set_athlete_style":
                return None
            visible = visible_session(request.view_args["session_id"])
            if visible is None:
                return jsonify({"error": "Session not found"}), 404
            owner_id, g.biomechanics_session = visible
            g.biomechanics_sessions_file = workspace_dir(owner_id) / "sessions.json"
            return None

    def request_sessions_file(user_id):
        return getattr(g, "biomechanics_sessions_file", None) or (
            _webapp_sessions_file(user_id) if user_id else None
        )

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
        sessions_file = request_sessions_file(user_id)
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

        job_id = uuid.uuid4().hex[:16]
        session_dir = VIDEO_DIR / job_id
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

        video_artifact = f"videos/{job_id}/raw.mp4"
        artifacts.save(video_artifact, target)
        _set_job(job_id, session_id, "queued", 0.0)

        user = getattr(g, "user", None)
        user_id = str(user.get("id")) if isinstance(user, dict) and user.get("id") else None
        sessions_file = request_sessions_file(user_id)
        manual_mode_raw = request.args.get("mode") or request.form.get("mode") or request.args.get("manual")
        manual_mode = str(manual_mode_raw or "").strip().lower() in {"1", "true", "yes", "manual", "manual_markers"}

        biomech_status = "manual_pending" if manual_mode else "pending"

        _update_session_biomechanics(
            session_id,
            sessions_file=sessions_file,
            patch={
                "video_artifact": video_artifact,
                "video_id": job_id,
                "biomechanics_analysis_id": job_id,
                "biomechanics_status": biomech_status,
                "biomechanics_timestamp": None,
                "biomechanics_result_path": None,
            },
        )

        if manual_mode:
            _update_job(job_id, "manual_pending", 0.0, session_id=session_id)
            video_metadata = {}
            try:
                from javelin_tracker.biomechanics.utils.video import validate_video_readable

                video_metadata = validate_video_readable(target)
            except (ImportError, RuntimeError, ValueError, OSError):
                pass
            return jsonify(
                {
                    "status": "manual_pending",
                    "video_id": job_id,
                    "session_id": session_id,
                    "message": "Upload received. Awaiting manual landmarks.",
                    "video_metadata": video_metadata,
                }
            )

        if sessions_file is not None:
            EXECUTOR.submit(_process_video_job, job_id, session_id, target, sessions_file)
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
        session = getattr(g, "biomechanics_session", None)
        if job_id and session is not None and job_id not in {
            str(session.get("biomechanics_analysis_id") or ""), str(session.get("video_id") or "")
        }:
            return jsonify({"error": "Job not found"}), 404
        if not job_id:
            user = getattr(g, "user", None)
            user_id = str(user.get("id")) if isinstance(user, dict) and user.get("id") else None
            sessions_file = request_sessions_file(user_id)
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

        sessions_file = request_sessions_file(user_id)
        session = storage.get_session_by_id(session_id, sessions_file=sessions_file)
        if session is None:
            return jsonify({"error": "Session not found"}), 404

        payload = request.get_json(force=True, silent=True) or {}
        frames_raw = payload.get("frames") or []
        if not isinstance(frames_raw, list) or not frames_raw:
            return jsonify({"error": "frames array is required"}), 400

        video_meta = payload.get("video_metadata") or {}
        try:
            width = float(video_meta.get("width") or 0)
            height = float(video_meta.get("height") or 0)
            fps = float(video_meta.get("fps") or 30.0)
        except (AttributeError, TypeError, ValueError):
            return jsonify({"error": "Video dimensions and frame rate must be numeric."}), 400
        if not all(math.isfinite(value) for value in (width, height, fps)) or fps <= 0:
            return jsonify({"error": "Video dimensions and frame rate must be valid."}), 400
        joint_order_raw = payload.get("manual_joint_order")
        if not isinstance(joint_order_raw, list) or not all(
            isinstance(joint, str) and joint in JOINT_TO_LANDMARKS for joint in joint_order_raw
        ):
            joint_order_raw = MANUAL_JOINTS
        joint_order = tuple(joint_order_raw) or MANUAL_JOINTS
        sanitized_frames: dict[int, dict] = {}
        for frame in frames_raw:
            if not isinstance(frame, dict):
                continue
            landmarks = _coerce_manual_landmarks(frame.get("landmarks"), joint_order=joint_order)
            if not any(point[3] > 0 for point in landmarks):
                continue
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
            frame_idx = frame_idx if frame_idx is not None and frame_idx >= 0 else len(sanitized_frames)
            sanitized_frames[frame_idx] = {
                "frame_idx": frame_idx,
                "timestamp_ms": ts_ms if ts_ms is not None and math.isfinite(ts_ms) else frame_idx * 1000 / fps,
                "landmarks": landmarks,
                "pose_present": True,
                "valid": True,
                "landmarks_sane": True,
            }

        if not sanitized_frames:
            return jsonify({"error": "No usable frames provided"}), 400

        job_id = session.get("biomechanics_analysis_id") or session.get("video_id") or uuid.uuid4().hex[:16]
        _set_job(job_id, session_id, "processing", 0.0)

        pose_payload = {
            "video_id": job_id,
            "session_id": session_id,
            "video_metadata": {
                "width": width,
                "height": height,
                "fps": fps,
            },
            "frames": [sanitized_frames[index] for index in sorted(sanitized_frames)],
            "landmark_space": "pixel_normalized",
            "allowed_landmarks": list(ALLOWED_LANDMARK_INDICES),
        }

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
        EXECUTOR.submit(_process_manual_job, job_id, session_id, pose_payload, sessions_file)

        return jsonify({"status": "processing", "job_id": job_id, "session_id": session_id}), 202

    @app.post("/api/sessions/<session_id>/biomechanics/rerun")
    def biomechanics_rerun(session_id: str):
        user = getattr(g, "user", None)
        user_id = str(user.get("id")) if isinstance(user, dict) and user.get("id") else None
        if not user_id:
            return jsonify({"error": "Login required"}), 400

        sessions_file = request_sessions_file(user_id)
        session = storage.get_session_by_id(session_id, sessions_file=sessions_file)
        if session is None:
            return jsonify({"error": "Session not found"}), 404

        raw_video = _video_source(session, session_id)
        if raw_video is None:
            return jsonify({"error": "No uploaded video found for session"}), 404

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

        EXECUTOR.submit(_process_video_job, job_id, session_id, raw_video, sessions_file)
        return jsonify({"status": "processing", "session_id": session_id, "video_id": job_id}), 202

    @app.get("/api/sessions/<session_id>/biomechanics/video")
    def biomechanics_video(session_id: str):
        session = getattr(g, "biomechanics_session", None)
        if session is None:
            user = getattr(g, "user", None)
            session = storage.get_session_by_id(
                session_id, sessions_file=request_sessions_file(user.get("id") if user else None)
            ) or {}
        video_path = _video_source(session, session_id)
        if video_path is None:
            return jsonify({"error": "Video not found"}), 404
        return send_file(video_path, mimetype="video/mp4", conditional=True)

    @app.get("/api/sessions/<session_id>/biomechanics/pose")
    def biomechanics_pose(session_id: str):
        user = getattr(g, "user", None)
        user_id = str(user.get("id")) if isinstance(user, dict) and user.get("id") else None
        sessions_file = request_sessions_file(user_id)
        session = storage.get_session_by_id(session_id, sessions_file=sessions_file)
        if session is None:
            return jsonify({"error": "Session not found"}), 404

        job_id = session.get("biomechanics_analysis_id") or session.get("video_id")
        if not job_id:
            return jsonify({"error": "No biomechanics job found for session"}), 404

        pose_path = VIDEO_DIR / str(job_id) / "pose_data.json"
        if not _restore_analysis(session, pose_path):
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
        sessions_file = request_sessions_file(user_id)
        session = storage.get_session_by_id(session_id, sessions_file=sessions_file)
        if session is None:
            return jsonify({"error": "Session not found"}), 404

        job_id = session.get("biomechanics_analysis_id") or session.get("video_id")
        if not job_id:
            return jsonify({"error": "No biomechanics job found for session"}), 404

        report_path = VIDEO_DIR / str(job_id) / "confidence_report.json"
        if not _restore_analysis(session, report_path):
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
        sessions_file = request_sessions_file(user_id)
        session = storage.get_session_by_id(session_id, sessions_file=sessions_file)
        if session is None:
            return jsonify({"error": "Session not found"}), 404

        job_id = session.get("biomechanics_analysis_id") or session.get("video_id")
        if not job_id:
            return jsonify({"error": "No biomechanics job found for session"}), 404

        log_path = VIDEO_DIR / str(job_id) / "confidence_log.jsonl"
        if not _restore_analysis(session, log_path):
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

        row = next(
            (item for item in storage.records("athletes") if item["name"].casefold() == athlete_name.casefold()),
            None,
        )
        if row is None:
            return jsonify({"error": "Athlete not found"}), 404
        athlete_id, canonical_name = row["id"], row["name"]
        storage.update_record("athletes", athlete_id, {"throwing_style": style_text, "updated_at": _now_iso()})

        logger.info("Set throwing_style=%s for athlete=%s (%s)", style_text, canonical_name, athlete_id)
        return jsonify({"athlete_id": athlete_id, "athlete": canonical_name, "throwing_style": style_text}), 200
