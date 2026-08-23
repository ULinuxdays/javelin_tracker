# Flip / Mirror Consistency Check

Objective: detect and prevent anchor misplacement caused by **horizontal flipping** (e.g. `cv2.flip`) or **mirrored display rendering** (e.g. CSS `transform: scaleX(-1)`) without the corresponding coordinate correction.

This is implementation-neutral but mathematically explicit.

Related:
- `docs/coordinate_conventions.md` (coordinate spaces + transforms)
- `docs/resize_letterboxing_verification.md` (resize/padding/crop drift diagnosis)
- `docs/crosshair_overlay_proof.md` (visual proof on saved frames)

---

## 1) Test protocol (deterministic)

### Step A — Identify where flipping could happen

Check all three stages:

1) **Before inference** (server):
   - Any `cv2.flip(frame, 1)` or equivalent.
2) **After inference** (server):
   - Any post-process that mirrors coordinates, or swaps left/right landmark indices.
3) **Display-only** (client):
   - Any CSS transform that mirrors the `<video>` or its container.

Repository quick checks:

- Search for OpenCV flips: `rg -n "cv2\\.flip\\(|flip\\(" -S javelin_tracker scripts`
- Search for CSS mirrors: `rg -n "scaleX\\(-1\\)|transform:.*scale\\(-1" -S javelin_tracker/webapp`

Policy recommendation: **prefer no flipping anywhere**. If flipping is required for a specific camera/source, it must be explicitly recorded and applied exactly once, in a single well-defined place.

### Step B — Measure left/right order stability in landmarks (sanity)

For each frame, compute the sign of:

```
Δx_shoulders = x_left_shoulder - x_right_shoulder
```

If the sign flips frequently over time (excluding low-confidence frames), that usually indicates:

- left/right identity swaps (tracking confusion), or
- inconsistent mirroring (flip applied sometimes, not always).

In this repo, the pose pipeline writes this diagnostic into:

- `data/biomechanics/videos/<job_id>/confidence_report.json` → `mirror_consistency`

Interpretation:

- `relation_flips` large or `swap_suspected=true` ⇒ investigate flips or identity swaps.
- A stable majority relation alone does **not** prove mirroring (it depends on camera viewpoint).

### Step C — Visual confirmation (proof)

Use crosshair overlays to see whether labeled landmarks land on the correct visible joints:

```
.venv/bin/python scripts/crosshair_overlay_proof.py \
  --video data/biomechanics/videos/<session_id>/raw.mp4 \
  --pose-json data/biomechanics/videos/<job_id>/pose_data.json \
  --landmarks left_shoulder,right_elbow,right_wrist \
  --sequence --sequence-len 60
```

Outcomes:

- Crosshairs consistently on the wrong side (left/right swapped) ⇒ mirroring mismatch.
- Crosshairs correct in exported PNGs but wrong in UI ⇒ display mirroring or canvas mapping issue.

---

## 2) Definitive policy (where flipping is allowed)

**Default**: flipping is not allowed anywhere.

If you must support mirrored sources, choose exactly one place:

### Option 1 — Correct at ingest (preferred for reproducibility)

Re-encode the video unmirrored and store it as canonical input. This avoids hidden coordinate transforms and keeps metrics consistent.

### Option 2 — Correct after inference (acceptable, easiest to reason about)

If inference is performed on mirrored frames (or the file itself is mirrored), apply a single correction to the landmark x-coordinate immediately after inference and before saving outputs, and store an explicit `"mirror_x": true` flag in the job/session metadata.

### Option 3 — Display mirroring (only if you also mirror the overlay)

If you intentionally mirror the `<video>` in the UI, you must apply the exact same mirror transform to the overlay coordinates (or mirror the canvas).

Never mirror only one of video/overlay.

---

## 3) Correction formulas (mathematically explicit)

Let:
- frame width in pixels be `W`.
- normalized x coordinate be `x_norm ∈ ℝ` (usually around `[0,1]`).
- pixel x coordinate be `x_px`.

### Pixel space (FramePx)

Horizontal flip:

```
x_px' = (W - 1) - x_px
```

### Normalized image space (ImageNorm)

Horizontal flip:

```
x_norm' = 1 - x_norm
```

Notes:

- Apply the flip in the **same coordinate space** you are currently using.
- Do not mix spaces (e.g., don’t apply `W-1-x` to normalized coordinates).

---

## 4) Where to apply corrections (decision table)

| Flip occurs in… | Video display is… | Fix to apply |
|---|---|---|
| Before inference | not mirrored | flip x of landmarks once after inference (`x' = 1-x` or `W-1-x`) |
| After inference | not mirrored | remove the post-flip (or flip back to cancel) |
| Display only (CSS) | mirrored | mirror overlay coordinates/canvas the same way |
| Both inference and display | mirrored | either remove one flip, or ensure two flips cancel consistently |

---

## 5) Acceptance tests

### A) Coordinate-system invariant

In the final display coordinate system, the relative order between paired joints must be stable over time:

```
sign(x_left_shoulder - x_right_shoulder) is stable for most confident frames
```

This prevents “sometimes mirrored” behavior.

### B) Visual invariant (ground truth for UX)

In both:
- saved crosshair frames, and
- the UI overlay,

anchors must sit on the visible joint locations (no systematic mirroring).

Practical target:

- ≥50 consecutive frames in the delivery→release window with correct placement for at least 3 landmarks.

