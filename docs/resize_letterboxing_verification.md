# Resize / Aspect Ratio / Letterboxing Verification

Objective: diagnose and eliminate anchor drift caused by **resizing, padding/letterboxing, or cropping** differences between:

1) what the pose model “sees” during inference, and  
2) what the browser displays (video element + overlay canvas).

This document is procedural + mathematical: there should be **exactly one authoritative width/height** at each stage, and explicit transforms between them.

See also: `docs/coordinate_conventions.md` (coordinate spaces and baseline transforms).

---

## 1) Resize modes (authoritative definitions)

### A) Direct resize (“stretch”)

The input image is resized to `(W_in, H_in)` regardless of aspect ratio.

- Pros: simple.
- Cons: distorts geometry; can shift angles and make anchors look “off”.

### B) Aspect-preserving resize + padding (“contain” / letterbox)

The original image is scaled uniformly to fit inside `(W_in, H_in)` and padded.

- Pros: preserves geometry; avoids cropping.
- Cons: must correctly undo padding offsets when mapping back.

### C) Crop (ROI crop or “cover”)

A rectangular region is cropped from the original, optionally scaled afterward.

- Pros: increases effective resolution on the athlete.
- Cons: must add crop offsets when mapping back; can cut off limbs.

**In this repo today**

- Server inference uses **full frame** or **ROI crop** (mode C), and returns pose landmarks remapped to full-frame normalized space (`ImageNorm`).
- The web UI displays the video normally (no explicit `object-fit`), but fullscreen can introduce letterboxing at the *stage container* level (canvas must align to the video element rect).

---

## 2) Required logs (what to capture, and where)

### Server-side (inference geometry)

For each processed frame, log:

- `full_width`, `full_height`: decoded frame size (`W,H`) (authoritative original).
- `input_width`, `input_height`: the image size actually fed to the pose model (`W_in,H_in`).
- `roi_used`: `(x0,y0,x1,y1)` if ROI crop was used.
- `resize_mode`: `"full_frame"` or `"roi_crop"` (future-proof for letterboxing/cropping variants).

Where to see this today:

- `confidence_report.json` includes `inference_geometry`.
- `confidence_log.jsonl` (if enabled) includes per-frame `geometry`.

### Client-side (display geometry)

Log (or display) these values for the same moment:

- Natural video size: `video.videoWidth`, `video.videoHeight` (browser decode size).
- Displayed video rect: `video.getBoundingClientRect()` (CSS pixels).
- Stage rect (container): `stage.getBoundingClientRect()` (CSS pixels).
- Canvas backing store: `canvas.width`, `canvas.height` (device pixels).
- Canvas CSS size: `canvas.getBoundingClientRect()` (CSS pixels).
- DPR: `devicePixelRatio`.
- Offsets between stage and video (letterboxing):  
  `offsetX = videoRect.left - stageRect.left`, `offsetY = videoRect.top - stageRect.top`.

Goal: you can point to a single record and say: “This landmark was in `ImageNorm` from a `1280×720` frame, was drawn onto a `1920×1080` stage where the video rect was `1920×810` with a `135px` top offset.”

---

## 3) Transform math (model input → original frame)

Below, `x_in_px,y_in_px` are coordinates in **model input pixels** (not normalized), and `(W,H)` is the original decoded frame.

### A) Direct resize (“stretch”)

If the model input is a resized version of the full frame:

```
scale_x = W / W_in
scale_y = H / H_in

x_orig_px = x_in_px * scale_x
y_orig_px = y_in_px * scale_y
```

### B) Aspect-preserving resize + padding (“contain” / letterbox)

If the original was scaled uniformly and padded to fit `(W_in,H_in)`:

```
scale = min(W_in / W, H_in / H)
pad_x = (W_in - W * scale) / 2
pad_y = (H_in - H * scale) / 2

x_orig_px = (x_in_px - pad_x) / scale
y_orig_px = (y_in_px - pad_y) / scale
```

### C) Crop (ROI)

If the model saw a crop from the original:

Let ROI in original pixels be `(x0,y0,x1,y1)` and crop size be `(W_roi,H_roi)`.

If the model input is exactly the crop (no resize):

```
x_orig_px = x0 + x_in_px
y_orig_px = y0 + y_in_px
```

If the crop was resized to `(W_in,H_in)` before inference:

```
scale_x = W_roi / W_in
scale_y = H_roi / H_in

x_orig_px = x0 + x_in_px * scale_x
y_orig_px = y0 + y_in_px * scale_y
```

### Normalized landmark variant

If the model output is normalized to the model input (`x_in_norm ∈ [0,1]`):

```
x_in_px = x_in_norm * W_in
y_in_px = y_in_norm * H_in
```

Then apply the chosen mode’s mapping above.

---

## 4) Transform math (original frame → UI canvas)

This is the display-side equivalent. Use one of:

- **Direct** (canvas overlays the video element rect exactly), or
- **Contain/Cover** mapping when the video content is letterboxed *inside* its element (if you adopt `object-fit`).

See `docs/coordinate_conventions.md` for the authoritative formulas and naming conventions.

---

## 5) Acceptance test (50 consecutive frames)

### Server-side proof (saved overlays)

1) Pick a “debug-good” clip in `debug_assets/videos/`.
2) Run overlay export:
   - `.venv/bin/python scripts/biomech_repro.py run debug_assets/videos/<clip>.mp4`
3) Inspect exported overlays and confirm the right shoulder (landmark 12) sits on the shoulder for **≥50 consecutive frames**.

### UI proof (display overlays)

1) Open the biomechanics viewer and enable geometry debug:
   - Add `?biomech_debug=1` to the page URL (or set `localStorage.biomech_debug = "1"`).
2) Toggle fullscreen and confirm:
   - The overlay remains pinned to the video (no drift), and
   - The geometry debug shows stable `natural`, `video_css`, `canvas_backing`, and `letterbox_offset_css` values.
3) Scrub/play through **≥50 frames** in the delivery→release window and verify the shoulder dot stays attached.

If the overlay is correct in exported PNGs but drifts in the UI, the bug is almost always in:

- canvas CSS sizing vs backing store sizing,
- letterbox offsets between stage and the video element,
- or using the wrong authoritative `(W,H)` when mapping to the overlay.

