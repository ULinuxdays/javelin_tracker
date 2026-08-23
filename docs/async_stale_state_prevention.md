# Preventing Stale State in Async Updates (Biomechanics UI)

This repo’s biomechanics UI has multiple async streams:

- video playback time (`<video>`),
- background processing progress (HTTP polling),
- pose frames and derived metrics (HTTP fetch),
- overlay rendering (RAF loop).

To prevent “anchors detach / jump / mix across videos”, the UI follows a strict state model and drop-stale rules.

---

## 1) State model (IDs + monotonic ordering)

### Primary identifiers

- `session_id`: stable identifier for the user’s session.
- `job_id` / `video_id`: identifier for a specific analysis run of that session (changes on rerun).

### Pose set identity

A pose payload is valid only for the tuple:

```
pose_key = (session_id, job_id, stride)
```

### Frame ordering

Each pose frame must contain at least one monotonic key:

- `timestamp_ms` (preferred), or
- `frame_idx` (fallback).

The overlay selects frames by **video playback time** and must never render frames from a different `pose_key`.

---

## 2) Drop-stale rules (anti-race invariants)

### Request gating

For each async request stream (pose fetch, bundle fetch, progress polling):

- maintain a monotonic `request_id` (increment per request start),
- cancel previous request if possible (`AbortController`),
- apply results only if `request_id` is still current at completion.

This handles out-of-order arrivals deterministically.

### Session switches

When `session_id` changes:

- invalidate all in-flight requests,
- clear cached pose frames / “last good frame” fallback,
- reset overlay element state.

This prevents “mixed anchors” (old pose drawn over new video).

### Polling (no overlap)

Progress polling must be sequential (schedule next tick after the previous finishes), so older responses cannot overwrite newer ones.

---

## 3) Instrumentation (detect ordering bugs quickly)

With debug enabled (`?biomech_debug=1`):

- Log a “rect-map” record showing `W/H`, the video bounding rect, and mapped sample points.
- Warn if the renderer draws an older frame while playback time is increasing:
  - log `lastRenderedFrame` vs `incomingFrame` (`frame_idx`/`timestamp_ms`) + current playback time.

These logs make stale state and out-of-order rendering obvious without dumping full landmark arrays.

---

## 4) Acceptance criteria

- While playing forward (no scrubbing), anchors never jump backward in time.
- Switching sessions/videos never shows anchors from the previous session.
- Rerun analysis for the same session never mixes old/new job outputs in the UI.

Implementation reference:

- Pose request gating + reset: `javelin_tracker/webapp/frontend/BiomechanicsViewer.jsx`
- Bundle/poll gating: `javelin_tracker/webapp/frontend/BiomechanicsViewer.jsx`
- Lab progress polling gating: `javelin_tracker/webapp/static/js/app.js`

