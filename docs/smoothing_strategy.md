# Smoothing Strategy for Landmark Trajectories

Goal: reduce jitter in landmark trajectories so anchors look “attached” and derived biomechanics (angles/velocities) are stable, without adding obvious lag during the fast delivery→release phase.

## Default Choice: One Euro Filter (with confidence adaptation)

The project uses a **One Euro filter** as the default post-processing smoother because it:

- Smooths aggressively when motion is slow (reduces jitter).
- Automatically relaxes smoothing when motion is fast (reduces lag during release).
- Works in both “real-time” rendering and offline processing.

Implementation:

- `javelin_tracker/biomechanics/utils/filtering.py`
  - `one_euro_smooth_landmarks(...)`
  - `smoothing_quality_report(...)` (quantifies improvement)
- Integrated in the pose pipeline:
  - `javelin_tracker/biomechanics/pose_estimation/pipeline.py` (writes a compact QC report into `processing_stats.smoothing`)

### Parameter Defaults

Default parameters (tuned for sports clips):

- `min_cutoff_hz = 1.3`
- `beta = 0.45`
- `d_cutoff_hz = 1.0`
- `confidence_floor = 0.05` (below this: hold last filtered value)
- `min_cutoff_low_conf_ratio = 0.35` (low confidence ⇒ smaller cutoff ⇒ stronger smoothing)

### Confidence + Speed Adaptation Rules

Per joint, per frame:

- Compute speed from the filtered derivative (One Euro standard).
- Cutoff increases with speed: `cutoff = min_cutoff + beta * speed`.
- **Lower confidence** reduces the cutoff and reduces `beta` (so the filter doesn’t “chase” noise).
- Extremely low confidence (`conf < confidence_floor`) is treated as missing: the filter **holds** the last filtered value.

## Missing Data Behavior (Interaction With Overlay Policy)

- Backend smoothing runs on the pose trajectory and preserves a per-landmark confidence stream.
- The website overlay additionally applies a deterministic missing-data policy (per-joint skip/hold/interpolate/fade) documented in `docs/missing_data_handling_policy.md`.

## Quantifying Improvement (QC Metrics)

The pipeline computes a lightweight report via `smoothing_quality_report(...)`:

- **Stationary jitter ratio**: compares the std-dev of small displacements (raw vs smoothed) for each joint.
- **Peak-speed lag (frames)**: difference between the frame of max speed in the raw vs smoothed sequence (proxy for lag).

These are stored in the pose JSON as:

- `processing_stats.smoothing.qc`

## Tuning (Environment Variables)

These are read via the `THROWS_TRACKER_` prefix (legacy `JAVELIN_TRACKER_` also works), e.g.:

- `THROWS_TRACKER_POSE_SMOOTHER=one_euro|savgol|none`
- `THROWS_TRACKER_POSE_ONE_EURO_MIN_CUTOFF_HZ=1.3`
- `THROWS_TRACKER_POSE_ONE_EURO_BETA=0.45`
- `THROWS_TRACKER_POSE_ONE_EURO_D_CUTOFF_HZ=1.0`
- `THROWS_TRACKER_POSE_ONE_EURO_CONF_FLOOR=0.05`
- `THROWS_TRACKER_POSE_ONE_EURO_LOW_CONF_RATIO=0.35`

## Acceptance Criteria

- Visible jitter decreases without obvious lag (especially at release).
- Angle/velocity charts do not show frame-to-frame “sawtooth” noise.
- Crosshair overlay debug (saved frames) shows stable attachment on key joints.
- QC report shows `median_stationary_jitter_ratio < 1.0` for key joints in typical clips.

