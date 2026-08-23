# Coordinate Convention Audit (Normalized vs Pixel vs World)

This document formalizes the coordinate conventions used across the biomechanics pipeline to prevent “anchors don’t attach to joints” bugs caused by mixing spaces or applying transforms incorrectly.

## Coordinate spaces (authoritative)

| Space | Name (recommended) | Axes / origin | Allowed range | Used by | Notes |
|---|---|---|---|---|---|
| Normalized image | `ImageNorm` | `x` right, `y` down, origin at decoded frame top-left | `x_norm,y_norm ∈ ℝ` (typically near `[0,1]`) | Pose output (`pose_data.json`) | Canonical storage format for 2D joints in this repo. Joints can be <0 or >1 when off-screen. |
| Frame pixels | `FramePx` | `x` right, `y` down, origin at decoded frame top-left | `x_px ∈ [0,W)`, `y_px ∈ [0,H)` | Metrics, QC, debugging overlays | `W,H` are the decoded frame dimensions. |
| Canvas pixels | `CanvasPx` | `x` right, `y` down, origin at overlay canvas top-left | `x_canvas ∈ [0,CW)`, `y_canvas ∈ [0,CH)` | Web UI overlay (`BiomechanicsViewer.jsx`) | `CW,CH` are the backing-store canvas dimensions (CSS pixels × DPR). |
| World 3D | `World3D` | model/world axes (not screen) | depends on model | (not used for 2D overlay) | **Never** use world coords to place 2D anchors. |
| ROI-crop normalized (internal) | `RoiNorm` | normalized to cropped ROI | `x_roi,y_roi ∈ [0,1]` | PoseDetector internals | Must be remapped to `ImageNorm` before leaving the detector. |

### What’s stored today

- `PoseDetector.process_frame()` returns `landmarks: list[33]` as `(x, y, z, confidence)`.
  - `x,y` are **normalized to the full decoded frame** (`ImageNorm`) in this repo.
    - If the detector used an ROI crop, it remaps `RoiNorm → ImageNorm` before returning.
  - `z` is **not** a 2D screen coordinate. Treat it as depth-like metadata:
    - In MediaPipe pose, `z` is typically in “image width units” (and may be negative when closer to camera).
    - ROI remapping scales `z` by `(roi_width / full_width)` so it stays comparable across crops.
- The web overlay draws using `x,y` only (2D). `z` must never be used to position 2D anchors.

## Required transform formulas

Let:
- Frame dimensions: `W` (width), `H` (height) in pixels.
- Canvas backing dimensions: `CW`, `CH` in pixels (after multiplying CSS size by DPR).
- A joint in normalized image coords: `(x_norm, y_norm)`.

### 1) `ImageNorm → FramePx`

```
x_px = x_norm * W
y_px = y_norm * H
```

### 2) `FramePx → ImageNorm`

```
x_norm = x_px / W
y_norm = y_px / H
```

### 3) `FramePx → CanvasPx` (no letterboxing)

This is valid when the displayed video content occupies the same rectangle as the overlay canvas (the project’s default: the canvas is absolutely positioned over the `<video>` element and sized to its bounding box).

```
x_canvas = (x_px / W) * CW
y_canvas = (y_px / H) * CH
```

### 4) `FramePx → CanvasPx` (object-fit: contain letterboxing)

If the video is rendered inside a fixed-size box with `object-fit: contain`, the content is letterboxed. In that case, you must include offsets:

```
scale = min(CW / W, CH / H)
dispW = W * scale
dispH = H * scale
offX  = (CW - dispW) / 2
offY  = (CH - dispH) / 2

x_canvas = offX + x_px * scale
y_canvas = offY + y_px * scale
```

### 5) `FramePx → CanvasPx` (object-fit: cover cropping)

If the video is rendered with `object-fit: cover`, the content is cropped. Offsets differ:

```
scale = max(CW / W, CH / H)
dispW = W * scale
dispH = H * scale
offX  = (CW - dispW) / 2   # typically negative
offY  = (CH - dispH) / 2   # typically negative

x_canvas = offX + x_px * scale
y_canvas = offY + y_px * scale
```

### 6) `FramePx → ScreenPx` (CSS pixels via bounding rect)

This is the **DOM/UI integration** variant used when anchors need true on-screen coordinates.

Let `rect = video.getBoundingClientRect()` (CSS pixels) for the displayed video element.

First map into the video element’s local CSS pixel space using the same formulas as `FramePx → CanvasPx`,
but substitute:

- `CW = rect.width`
- `CH = rect.height`

Then convert to viewport/screen coordinates:

```
screen_x = rect.left + x_css
screen_y = rect.top  + y_css
```

**Important**

- Always prefer the **video element’s** bounding rect as the source of truth.
- If you only have a container rect (e.g., a fullscreen stage), you must add letterbox offsets:
  `offsetX = videoRect.left - containerRect.left`, `offsetY = videoRect.top - containerRect.top`,
  and position the overlay relative to the container using those offsets.

## Where transforms must occur (do not deviate)

### Server-side

- `javelin_tracker/biomechanics/pose_estimation/pose_detector.py`
  - Internal (optional): `RoiNorm → ImageNorm` remap happens here.
  - Output landmark `x,y` must be `ImageNorm` (full-frame normalized).
- `javelin_tracker/biomechanics/pose_estimation/pipeline.py`
  - Persists pose as `ImageNorm` in `pose_data.json` (plus confidence).
  - Smoothing must not silently change the coordinate space.
- `javelin_tracker/biomechanics/metrics/*`
  - Any kinematic computation that requires distances/velocities in pixels must convert `ImageNorm → FramePx` using `video_metadata.width/height`.

### Client-side (web UI)

- `javelin_tracker/webapp/frontend/BiomechanicsViewer.jsx`
  - Overlay draw is in `CanvasPx`.
  - Convert `ImageNorm → CanvasPx` using `video_metadata.width/height` + current canvas backing size.
  - If the CSS/layout changes to introduce letterboxing/cropping, switch to the “contain/cover” formulas above.

## Forbidden mixes (hard rules)

- Never feed `World3D` coordinates into a 2D overlay transform.
- Never use ROI-crop-normalized coordinates (`RoiNorm`) for drawing unless they are remapped to `ImageNorm` first.
- Never apply `ImageNorm → FramePx` twice.
- Never apply a `FramePx → CanvasPx` transform that assumes `(W,H)` from the ROI/inference input when the displayed video is the full decoded frame.

## Validation invariants (must always hold)

### For normalized landmarks (`ImageNorm`)

For any frame where `pose_present == true`:

- `x_norm` and `y_norm` are finite real numbers.
- Values far outside the screen (e.g. `x_norm < -0.5` or `x_norm > 1.5`) are suspect and should be treated as invalid for drawing unless you intentionally support “off-screen” anchors.
- If you clamp for drawing, clamp **in normalized space** (do not reinterpret as pixels).

### For pixel coordinates (`FramePx`)

- `0 ≤ x_px < W` and `0 ≤ y_px < H`.
- All pixel coords must be finite (no NaN/Inf).

### For canvas coordinates (`CanvasPx`)

- `0 ≤ x_canvas < CW` and `0 ≤ y_canvas < CH` for on-screen landmarks.
- Canvas backing size must match `getBoundingClientRect() * devicePixelRatio` (otherwise anchors drift).

## Common failure modes checklist

1) **Forgot to multiply by width/height** (`ImageNorm` mistakenly treated as pixels).
2) **Width/height swapped** (`x * H`, `y * W`).
3) **Transforms applied twice** (normalized→pixel→normalized→pixel).
4) **Using inference/ROI dimensions instead of decoded frame dimensions**.
5) **Canvas backing store not scaled by DPR** (appears offset/blurry).
6) **Letterboxing introduced by CSS/layout** but offsets not applied.
7) **Clamping/threshold logic changes the coordinate space** (e.g., smoothing outputs out-of-range values then a “normalized vs pixel” heuristic misclassifies them).
8) **Timestamp/frame mismatch** causes the overlay to draw the wrong frame’s landmarks (appears like anchors drift even if transforms are correct).

## Acceptance test (visual proof)

Goal: overlay a known landmark location on a saved frame and verify it lands on the joint.

Recommended procedure (deterministic):

1) Choose a “debug-good” clip per `debug_assets/README.md` and place it in `debug_assets/videos/`.
2) Run the reproducibility harness to export overlay frames:
   - `.venv/bin/python scripts/biomech_repro.py run debug_assets/videos/<clip>.mp4`
3) Pick a specific frame (e.g., the first delivery frame) and confirm:
   - The saved overlay image dot for `right_shoulder` (index 12) sits on the athlete’s shoulder.
4) If the dot is consistently offset:
   - It’s almost always a coordinate transform bug (wrong `(W,H)`, letterboxing, ROI remap error).
5) If the dot “floats” or snaps to background intermittently:
   - It’s usually pose inference confidence/occlusion (see `confidence_report.json` and `confidence_log.jsonl`).
