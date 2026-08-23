# Bounding-Rect Coordinate Mapping (Canonical → On-Screen)

This document defines the deterministic mapping used to convert **canonical landmark coordinates** (full-frame pixels) into **actual on-screen positions** in the web UI.

Goal: anchors do not drift when the UI scales (resize/fullscreen/device rotation).

This is implemented in `javelin_tracker/webapp/frontend/BiomechanicsViewer.jsx` via:

- `_mapFramePxToVideoCss(...)`
- `_mapFramePxToScreen(...)`

---

## Inputs

- Canonical landmark position in full-frame pixels: `(x_px, y_px)`
- Intrinsic video size: `(W, H)` (decoded frame size)
  - In UI: `pose.video_metadata.width/height` (fallback: `video.videoWidth/video.videoHeight`)
- Rendered video bounding rect (CSS pixels):
  - `rect = video.getBoundingClientRect()`
  - `rect.width`, `rect.height`, `rect.left`, `rect.top`
- `object-fit` mode of the `<video>` element:
  - `getComputedStyle(video).objectFit` (default effectively behaves like “contain” for this UI)

---

## Mapping formulas

### A) Local coords inside the displayed video element (CSS pixels)

When there is no letterboxing inside the element (equivalent to a “stretch”/fill mapping):

```
scaleX = rect.width  / W
scaleY = rect.height / H

x_css = x_px * scaleX
y_css = y_px * scaleY
```

If `object-fit` introduces letterboxing/cropping, use the contain/cover formulas in `docs/coordinate_conventions.md`
but substitute `CW = rect.width` and `CH = rect.height`.

### B) Viewport/screen coords (CSS pixels)

```
screenX = rect.left + x_css
screenY = rect.top  + y_css
```

---

## Which rect to use (authoritative rule)

- Use the **video element rect** (`video.getBoundingClientRect()`) for coordinate math.
- Do not use a container/stage rect for mapping.

If an overlay must be positioned relative to a container (e.g., fullscreen stage), compute container offsets:

```
offsetX = videoRect.left - containerRect.left
offsetY = videoRect.top  - containerRect.top
```

Then pin the overlay to the video element location within the container using `(offsetX, offsetY)`.

---

## Diagnostic routine (built-in)

Enable debug logging in the UI:

- Add `?biomech_debug=1` to the page URL, or set `localStorage.biomech_debug = "1"`.

The viewer logs a throttled `[biomech] rect-map` record containing:

- `frame_wh` (W/H)
- `video_rect` (left/top/width/height)
- `scale_fill` (scaleX/scaleY)
- a few `sample_points` mapped into `video_css` and `screen_px`

This makes resize/rotation drift explainable by inspecting exact numbers.

---

## Acceptance criteria

- Resizing the browser window keeps anchors attached to the same joints (no systematic offset).
- Entering/exiting fullscreen keeps anchors attached (no drift caused by container letterboxing).
- Rotating a device (orientation change) keeps anchors attached after the layout reflows.

