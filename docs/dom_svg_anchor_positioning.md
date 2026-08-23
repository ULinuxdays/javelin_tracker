# DOM/SVG Anchor Overlay Positioning Spec

This repo primarily renders pose overlays on a `<canvas>`, but the same coordinate pipeline can render anchors as **DOM/SVG elements** (useful for debugging layout/letterboxing issues).

This document defines the **layout invariants** required so joints/anchors attach correctly over a `<video>` element across:

- responsive resizes,
- fullscreen,
- `object-fit` letterboxing inside the video element,
- and stage-level letterboxing (container vs video rect mismatch).

---

## 1) Required layout (container + overlay)

**Container (the positioning context)**

- Must be `position: relative`.
- Must be the shared parent of:
  - `<video>` (the displayed video element)
  - overlay elements (SVG or absolutely positioned DOM anchors)
- Should set `overflow: hidden` so anchors don’t leak outside rounded corners.

In this repo, `.video-stage` is the required container.

**Overlay (SVG/DOM anchors)**

- Must be `position: absolute`.
- Must be pinned to the **video element rect**, not the container rect:
  - In fullscreen, the stage/container may be letterboxed while the video has a different rect.
- Must be `pointer-events: none` so anchors never block controls or scrubbing.
- Must have a higher stacking order than the video:
  - `z-index: 2` is sufficient (video defaults below).

---

## 2) Coordinate origin + offsets (letterboxing policy)

There are three relevant rectangles:

1) **Full frame pixel space** (canonical biomechanics space): `(0..W, 0..H)`
2) **Displayed video element rect** in CSS pixels: `video.getBoundingClientRect()` → `(cssW, cssH)`
3) **Video content rect inside the element** (when `object-fit: contain/cover/…`):
   - A scaled + offset mapping from full-frame pixels into the element’s content box.

Rules:

- Anchor math must start from **canonical full-frame pixels**.
- Anchors must be mapped into the displayed element via an `object-fit` aware transform:
  - include `offX/offY` offsets so anchors track correctly in letterboxed areas.
- If the overlay is positioned relative to the container (stage), it must also include
  stage-level offsets:
  - `offsetX = videoRect.left - stageRect.left`
  - `offsetY = videoRect.top - stageRect.top`

This prevents a very common bug: anchors match in normal view but drift in fullscreen.

---

## 3) SVG specifics

SVG has its own coordinate space. To avoid accidental double-scaling:

- Set the overlay SVG CSS size to match the displayed video rect (in CSS pixels).
- Set `viewBox="0 0 cssW cssH"` so SVG units equal CSS pixels.
- Draw anchors using **CSS pixel coordinates** in that `viewBox` space.

Do not mix:

- SVG `viewBox` units (CSS px) with canvas backing pixels (DPR-scaled),
- or world/3D coords with 2D screen placement.

---

## 4) Acceptance tests (UI)

### A) Corner alignment

Enable debug mode and verify the dashed “content rect” outline matches the true video content region:

- Add `?biomech_debug=1` to the URL, or set `localStorage.biomech_debug = "1"`.

Then:

1) Resize the window and toggle fullscreen.
2) Confirm the debug outline remains stable and flush with the displayed video content (no drift).

### B) Anchor attachment (≥50 consecutive frames)

1) Enable SVG overlay mode:
   - Add `?biomech_dom=1` to the URL, or set `localStorage.biomech_dom = "1"`.
2) Play/scrub through the delivery→release window.
3) Confirm key joints (right shoulder/elbow/wrist, hips) remain attached for ≥50 frames.

If anchors drift:

- consistent offset → wrong letterbox offsets / wrong rect pinned,
- mirrored left/right → flip mismatch,
- intermittent large jumps → confidence loss or identity swap.

