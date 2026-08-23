# Biomechanics Web UI: End-to-End Code Path (Upload → Pose → Overlay)

This document maps the **exact execution path** used when a user uploads a video via the web UI and the system renders pose “anchor points” (joints) over the video.

Goal: a developer can trace **one frame** from upload → decoded frame → inferred landmarks → on-screen anchor placement.

See also:
- `docs/coordinate_conventions.md` (authoritative coordinate-space definitions + transform math)
- `docs/resize_letterboxing_verification.md` (resize/aspect/letterboxing diagnosis + acceptance test)
- `docs/flip_mirror_consistency.md` (flip/mirror mismatch diagnosis + correction formulas)
- `docs/async_stale_state_prevention.md` (drop-stale rules for async UI updates)
- `docs/debug_skeleton_mode.md` (UI toggle to visualize mapping errors fast)

---

## Entry points (pages)

- Biomechanics lab page: `javelin_tracker/webapp/templates/biomechanics.html`
  - Drag & drop upload UI lives here.
  - The React viewer mounts into `#biomechanicsViewerRoot`.
- Session detail page: `javelin_tracker/webapp/templates/session_detail.html`
  - The same React viewer can mount into `#biomechanicsViewerRoot` under the “View Biomechanics” tab.

---

## Server-side chain (request → storage → background job → outputs)

### 1) Create session (web UI)

- `POST /api/sessions` → `javelin_tracker/webapp/__init__.py` `api_create_session()`
  - Persists the session record (user-scoped file under `data/webapp/userspace/<user_id>/sessions.json`).

### 2) Upload video + enqueue processing

- `POST /api/sessions/<session_id>/upload-video` → `javelin_tracker/webapp/routes_biomechanics.py` `upload_video()`
  - Saves file to: `data/biomechanics/videos/<session_id>/raw.mp4`
  - Creates `job_id` and stores job status in: `data/biomechanics/biomechanics_jobs.db`
  - Updates session fields: `video_id`, `biomechanics_analysis_id`, `biomechanics_status="pending"`
  - Submits background work via `ThreadPoolExecutor`.

### 3) Background processing (Pose → QC → Metrics → optional comparison/feedback)

- `javelin_tracker/webapp/routes_biomechanics.py` `_process_video_job(job_id, session_id, video_path, user_id)`
  - **Pose extraction**: `javelin_tracker/biomechanics/pose_estimation/pipeline.py` `PosePipeline.process_video()`
    - Frame decode: `javelin_tracker/biomechanics/utils/video.py` `extract_frames()`
    - Per-frame inference: `javelin_tracker/biomechanics/pose_estimation/pose_detector.py` `PoseDetector.process_frame()`
    - Optional refinement: `javelin_tracker/biomechanics/pose_estimation/optical_flow_refiner.py` `OpticalFlowLandmarkRefiner.refine()`
    - Smoothing/outlier handling: `javelin_tracker/biomechanics/utils/filtering.py`
    - Output: `data/biomechanics/videos/<job_id>/pose_data.json`
  - **Pose QC**: `javelin_tracker/biomechanics/utils/validation.py` `validate_pose_quality()`
    - Writes QC summary into the same pose JSON under `payload["quality"]`.
  - **Metrics**: `javelin_tracker/biomechanics/metrics/pipeline.py` `MetricsPipeline.compute_metrics()`
    - Converts normalized → pixel coords when needed
    - Detects phases and defines `analysis_window` (delivery→release window)
    - Filters angles/kinematics to the engaged window (to avoid long run-ups dominating charts)
    - Output: `data/biomechanics/sessions/<session_id>/metrics.json`
  - **Optional comparison/feedback**:
    - `javelin_tracker/biomechanics/comparison/reporter.py` `generate_comparison_report()`
    - `javelin_tracker/biomechanics/feedback/generator.py` `generate_feedback()`
  - Updates session fields: `biomechanics_status="complete"`, `biomechanics_result_path`, timestamps.

### 4) APIs consumed by the frontend

- `GET /api/sessions/<session_id>/biomechanics`
  - Returns: `{metrics, comparison, feedback}` when complete (or `{status, percent_complete}` when processing).
- `GET /api/sessions/<session_id>/biomechanics/progress`
  - Returns: `{status, percent_complete, error_message}` (polled by the UI).
- `GET /api/sessions/<session_id>/biomechanics/video`
  - Streams the uploaded `raw.mp4`.
- `GET /api/sessions/<session_id>/biomechanics/pose?stride=N`
  - Serves a **slim** pose payload with `frames[*].timestamp_ms` and `frames[*].landmarks`.

---

## Client-side chain (upload → polling → overlay drawing)

### 1) Upload orchestration (Biomechanics lab page)

- `javelin_tracker/webapp/static/js/app.js` `initBiomechanicsLab()`
  - Calls `POST /api/sessions`
  - Uploads the selected file with XHR progress: `uploadWithProgress()`
  - Starts polling: `startProgressPolling()`
  - Mounts the React viewer by calling `window.BiomechanicsViewer.mount(...)`.

### 2) Viewer data loading + progress polling

- `javelin_tracker/webapp/frontend/BiomechanicsViewer.jsx`
  - Loads the biomech bundle: `/api/sessions/<id>/biomechanics`
  - When processing: polls `/api/sessions/<id>/biomechanics/progress`
  - Loads pose frames: `/api/sessions/<id>/biomechanics/pose?stride=...`
  - Loads video: `/api/sessions/<id>/biomechanics/video`

### 3) Overlay rendering (anchors on screen)

- `javelin_tracker/webapp/frontend/BiomechanicsViewer.jsx` `VideoWithOverlay()`
  - Chooses a pose frame for the current playback time:
    - Uses `timestamp_ms` alignment when available
    - Falls back to `currentTime * fps` if timestamps are missing
  - Converts landmark coordinates → canvas pixels via `_toPixels()`
  - Draws edges/joints onto a canvas overlay sized to `getBoundingClientRect() * devicePixelRatio`

---

## Data format + transformation outline

```
Browser file -> multipart upload
-> raw.mp4 on disk
-> decode frame_bgr + timestamp_ms
-> PoseDetector: landmarks[33] as (x,y,z,conf) (usually normalized)
-> pose_data.json frames[*] (frame_idx, timestamp_ms, landmarks)
-> UI fetches slim pose JSON + streams raw video
-> UI selects nearest pose frame for video.currentTime
-> UI maps landmarks into canvas pixels and draws anchors
```

Where coordinate systems commonly change:
- Server inference returns **normalized** coords most of the time.
- Metrics code converts normalized → **pixel** coords for kinematics.
- UI re-converts normalized/pixel → **canvas** coords based on the rendered video size.

---

## Top suspects for “anchors don’t attach to joints”

1) **Timestamp/frame sync drift**
   - Variable-FPS clips or CAP_PROP_POS_MSEC jitter can make UI pick the wrong pose frame.
2) **Canvas scaling / letterboxing**
   - If the video is displayed with aspect-ratio constraints, canvas scaling must match.
3) **ROI crop/remap math**
   - A wrong ROI remap shifts joints consistently (everything looks “offset”).
4) **Optical-flow drift**
   - Refiner can “lock” to background texture when limbs are occluded.
5) **Smoothing/outlier interpolation**
   - A bad frame can contaminate many frames if smoothing/interpolation is too aggressive.

---

## Low-noise instrumentation plan

Add logs that let you trace one frame end-to-end without flooding output:

- Server job boundary logs (once per stage):
  - start/end pose extraction, qc, metrics, comparison, feedback (with durations).
- Sampled per-frame logs (every N frames, plus event-based):
  - `frame_idx`, `timestamp_ms` (decode) vs `detector_ts_ms` (inference), `avg_conf`, ROI bbox, person bbox.
- Invariant checks (log only on violation):
  - non-monotonic timestamps, missing landmarks, landmark count != 33, out-of-range normalized coords, ROI fallback triggered.
- UI debug overlay (optional toggle):
  - Show `currentTime`, selected `frame_idx`, `frame.timestamp_ms`, `naturalW/H`, `canvasW/H`, DPR to spot mapping mistakes quickly.

---

## Related debug tooling

- Repro harness (end-to-end + overlay exports): `scripts/biomech_repro.py`
- Debug clip protocol: `debug_assets/README.md`
- Freeze/verify runtime env: `docs/debug_env.md` + `scripts/debug_env.py`
