# Missing-Data Handling Policy (Biomechanics Overlay)

Goal: keep the on-screen kinematic skeleton stable and non-panicky when pose landmarks drop out (occlusion, motion blur, fast motion), without inventing unreliable joints.

This policy is deterministic: given the same `(timestamps, landmarks, confidences)` and fixed thresholds, it produces identical output across runs.

## Where It’s Implemented

- Frontend (website overlay): `javelin_tracker/webapp/frontend/BiomechanicsViewer.jsx`
  - `_computeMissingPolicyCache(...)` builds a per-frame/per-joint cache with `measured`, `held`, and `interpolated` points.
  - The renderer uses:
    - **Debug skeleton mode**: raw detections only.
    - **Normal mode**: the policy-filled points.

## Joint Tiers

- **Critical** (repaired): shoulders, elbows, wrists, hips
- **Important** (repaired, smaller windows): knees, ankles
- **Other** (not repaired): everything else

Rationale: javelin throw feedback depends most on arm + trunk chain; “other” joints are more likely to create nonsense anchors when confidence collapses.

## Coordinate + Validity Invariants

All overlay computations use **canonical full-frame pixel coordinates**.

Before drawing a joint/edge:

- Reject invalid points (`null`, `NaN`, `inf`, missing `x/y`)
- Hide very low-confidence points/edges to prevent “locking” onto background pixels

## Per-Joint Policy (Condition → Action)

For each frame `t` and joint `j`:

| Condition | Tier | Action |
|---|---|---|
| `conf >= threshold(tier)` and coords valid | any | **Measured**: draw pose output as-is (`src="m"`) |
| `conf < threshold` or missing | other | **Skip**: do not draw joint (no invention) |
| missing, has prev+next good, gap ≤ `interp_gap_ms(tier)` | critical/important | **Interpolate** (`src="i"`): linear `x/y` between neighbors; confidence scaled down |
| missing, has prev good, `dt ≤ hold_ms(tier)` | critical/important | **Hold** (`src="h"`): reuse last good `x/y`; confidence decays linearly to fade out |
| otherwise | critical/important | **Skip** |

Confidence for repaired points:

- Interpolate: `conf = min(conf_prev, conf_next) * interp_conf_scale`
- Hold: `conf = conf_prev * (1 - dt/hold_ms)`

## Default Thresholds (Tunable)

Defaults are set in `BiomechanicsViewer.jsx`:

- `conf_critical`: `0.35`
- `conf_important`: `0.25`
- `hold_ms_critical`: `260`
- `hold_ms_important`: `200`
- `interp_gap_ms_critical`: `280`
- `interp_gap_ms_important`: `220`
- `interp_conf_scale`: `0.6`
- `min_render_conf`: `0.05` (below this, held/interpolated points are dropped)

## Tracking Degraded / Failed (UI Messaging)

We compute a lightweight “tracking health” summary from critical joints:

- A frame is “OK” if ≥3 critical joints have `conf >= presentThr`.
- We compute the **maximum continuous bad interval** (`max_bad_ms`) inside the **analysis window** (delivery→release window) when available; otherwise we fall back to the full clip.
- Status:
  - **degraded** if `max_bad_ms >= 250ms` and `< 900ms`
  - **failed** if `max_bad_ms >= 900ms`

The UI shows:

- A warning banner for degraded tracking.
- An error banner for failed tracking.

## Debugging Workflow

- Use **Debug skeleton** to render raw detections (no hold/interp), so missing/low-confidence joints are obvious.
- Enable extra mapping diagnostics with `?biomech_debug=1`.

## Acceptance Criteria

- No crashes when pose is missing for any frame.
- Anchors are never drawn from invalid coordinates.
- Critical joints do not “teleport” across short gaps: they either hold/interpolate, then fade.
- If tracking drops for a long interval, the user sees a clear degraded/failed status in the UI.
