# Debug Skeleton Mode (UI Toggle)

Goal: make landmark/anchor mapping issues visually obvious without requiring deep logs.

This mode is designed for:

- left/right swaps,
- scaling/letterboxing drift,
- missing landmarks / low confidence,
- frame-sync issues that “look like” drift.

Implementation: `javelin_tracker/webapp/frontend/BiomechanicsViewer.jsx` (Video overlay card).

---

## Toggle / UX

- UI toggle: **“Debug skeleton”** button in the Video card header.
- Also enable via URL param: `?biomech_skeleton=1`.
- Persists via localStorage: `biomech_skeleton = "1"`.

Constraints:

- Must be easy to turn off (single button).
- Must work on mobile:
  - hover on desktop,
  - tap to “pin” a joint label on mobile.
- Must not destroy performance:
  - labels are limited to a small subset,
  - “inspect” label shows one joint at a time.

---

## Overlay elements (spec)

When enabled, the overlay shows:

1) **All landmark dots**
   - Color encodes side + confidence:
     - right-side joints: cyan
     - left-side joints: orange
     - low-confidence joints: red
2) **Skeleton edges**
   - Same side/confidence color logic as dots.
3) **Labels**
   - Always label a small javelin-relevant subset:
     - shoulders, elbows, wrists
     - hips, knees, ankles
   - “Inspector” label on hover/tap:
     - shows full landmark name + index + confidence.

---

## Skeleton edge list (what’s drawn)

The overlay uses the backend-provided skeleton edges:

- `/api/biomechanics/pose-landmarks` → `skeleton_edges_idx`

For debugging javelin throws, the most important chains to verify visually are:

- Arm: `shoulder → elbow → wrist` (left + right)
- Torso: `shoulders ↔ hips` and `left_hip ↔ right_hip`
- Leg: `hip → knee → ankle` (left + right)

If these chains “break” or connect incorrectly, it usually indicates index mapping issues or confidence dropouts.

---

## Label strategy (avoid clutter)

- Default labels: 12 joints (LS/RS/LE/RE/LW/RW/LH/RH/LK/RK/LA/RA).
- “Inspector” label:
  - Desktop: hover over a dot.
  - Mobile: tap a dot to pin; tap again to unpin.

This makes it obvious when:

- left/right are swapped (colors on the wrong side),
- points are being mapped to the wrong scale (labels drift consistently),
- points are missing (no dot/label) or low-confidence (red).

---

## Debugging workflow (what to look for first)

1) **Left/right sanity**
   - right side should be cyan; left side orange.
   - if swapped: suspect flip/mirror mismatch.
2) **Scaling/letterboxing**
   - if dots are consistently offset in one direction: suspect coordinate transform mismatch (wrong rect/scale).
3) **Confidence loss**
   - red dots/edges during fast/occluded frames indicate pose uncertainty (not a UI mapping bug).
4) **Frame sync**
   - if the skeleton “lags” behind the athlete’s motion (especially wrists): suspect timestamp/frame selection drift.

---

## Acceptance criteria

- Toggling debug skeleton on/off updates immediately (even when video is paused).
- Hover/tap correctly reveals the joint name/index (no mixed anchors across videos/sessions).
- Developer can quickly identify:
  - left/right swap,
  - scale mismatch,
  - missing points / low confidence,
  - and obvious frame-sync drift.

