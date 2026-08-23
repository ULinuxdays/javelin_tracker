# Crosshair Overlay Proof (Landmark → Pixel)

Goal: prove whether landmark-to-pixel conversion is correct using a minimal, unambiguous visual diagnostic.

This produces **backend artifacts** (PNG frames + logs) and avoids UI changes.

---

## 1) Minimal overlay spec

For each chosen frame:

- Select **1–3 landmarks** (recommended):
  - `left_shoulder` (11)
  - `right_elbow` (14)
  - `right_wrist` (16)
- Convert `(x,y)` to **pixel coordinates** using the authoritative decoded frame `(W,H)`:
  - If `(x,y)` is normalized (`ImageNorm`): `(x_px, y_px) = (x*W, y*H)`
  - If already pixels (`FramePx`): `(x_px, y_px) = (x, y)`
- Draw a **high-contrast crosshair** at `(x_px, y_px)`:
  - Horizontal + vertical lines, plus a small center dot.
- Add a text label near the crosshair:
  - `"{landmark_name} (x_px,y_px) c={confidence}"`
- Add a frame header (top-left):
  - `frame=<idx> t_ms=<timestamp> size=<W>x<H>`

---

## 2) Storage & naming rules

Script outputs to:

`debug_outputs/crosshair_overlay/<video_stem>/<run_id>/`

Files:

- `manifest.json` — run configuration + selected frames
- `frames.jsonl` — per-frame logs (geometry, bbox, computed coords)
- `frame_<frame_idx:06d>_crosshair.png` — rendered frames

This keeps artifacts stable and easy to diff between runs.

---

## 3) Frame selection guidelines

Recommended frames for debugging:

- **Start**: earliest frame where pose is present and landmarks are confident.
- **Mid**: midpoint frame (for baseline correctness).
- **Fast-motion**: a frame selected by max per-frame displacement of a fast joint (default: `right_wrist`).
- **Sequence**: export a run of ~50 consecutive frames around fast-motion to verify stability.

---

## 4) Interpretation guide (common outcomes)

- **Consistent offset (same direction, every frame)**:
  - Wrong `W/H` used (using ROI size or display size instead of decoded size),
  - or a missing letterbox offset in the UI,
  - or an ROI remap bug.
- **Mirrored left↔right**:
  - Horizontal flip applied (or missing) in one stage.
- **Rotated / width-height swap**:
  - Using `(H,W)` where `(W,H)` is required.
- **Intermittent large jumps**:
  - Confidence collapse (occlusion/motion blur),
  - identity swap (multi-person confusion),
  - or smoothing/refinement drift.
  - Check `confidence_report.json` / `confidence_log.jsonl` for the failing frames.
- **Correct in exported PNGs but wrong in the website overlay**:
  - Display mapping issue (canvas sizing, DPR, stage letterboxing).
  - Enable UI geometry debug with `?biomech_debug=1`.

---

## 5) Acceptance criteria

Success is visual and deterministic:

- At least **3 landmarks remain correctly placed** on the joint across a saved **sequence of frames** (recommend ≥50 frames around delivery→release).

---

## Command

Example:

```bash
.venv/bin/python scripts/crosshair_overlay_proof.py \
  --video data/biomechanics/videos/<session_id>/raw.mp4 \
  --pose-json data/biomechanics/videos/<job_id>/pose_data.json \
  --sequence
```

Custom landmarks:

```bash
.venv/bin/python scripts/crosshair_overlay_proof.py \
  --video ... \
  --pose-json ... \
  --landmarks left_shoulder,right_elbow,right_wrist \
  --fast-joint right_wrist \
  --sequence --sequence-len 60
```

