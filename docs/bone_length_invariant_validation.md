# Bone-Length Invariant Validation (Segment Length Sanity)

Goal: catch coordinate/overlay bugs by checking **approximate** invariants in the pose trajectory: certain limb segment lengths should be *roughly stable* in **full-frame pixel space**.

This is a validation heuristic, not a strict biomechanics claim. Pixel-space segment lengths can change due to:

- foreshortening (limb moves toward/away from camera)
- camera perspective and zoom
- body rotation relative to the camera

Even so, **large oscillations**, **sharp spikes**, or **systematic drift** are strong signals of tracking/geometry issues.

## Where It’s Implemented

- Confidence report generator: `javelin_tracker/biomechanics/pose_estimation/pipeline.py`
  - Adds `bone_length_invariants` into `confidence_report.json` written beside the pose JSON.
- Web UI (Tracking QC): `javelin_tracker/webapp/frontend/BiomechanicsViewer.jsx`
  - Shows a concise summary (flagged segments / most variable segments).

## Segments Monitored

The report monitors a stable subset of the skeleton:

- Arms:
  - `left_shoulder → left_elbow` (`upper_arm_left`)
  - `left_elbow → left_wrist` (`forearm_left`)
  - `right_shoulder → right_elbow` (`upper_arm_right`)
  - `right_elbow → right_wrist` (`forearm_right`)
- Legs:
  - `left_hip → left_knee` (`thigh_left`)
  - `left_knee → left_ankle` (`shank_left`)
  - `right_hip → right_knee` (`thigh_right`)
  - `right_knee → right_ankle` (`shank_right`)
- Torso / widths (useful for geometry bugs; perspective can affect these more):
  - `left_shoulder → left_hip` (`torso_left`)
  - `right_shoulder → right_hip` (`torso_right`)
  - `left_shoulder → right_shoulder` (`shoulder_width`)
  - `left_hip → right_hip` (`hip_width`)

## Computation Procedure

For each segment and each frame:

1. Convert stored landmarks to **canonical full-frame pixels** using video `width/height` and declared landmark space.
2. Compute segment length: `len_px = sqrt((x2-x1)^2 + (y2-y1)^2)`.
3. Build a **baseline median** length using only frames where both endpoints are high-confidence (`min_confidence`).
4. For all “present” frames (endpoints above `min_present_conf`), compute relative deviation:
   - `rel_dev = abs(len_px - median_px) / median_px`
5. Flag frames where `rel_dev > rel_dev_threshold`.

The report stores:

- `median_px`, `p05_px`, `p95_px`, `std_over_median` (variability summary)
- flagged frame indices + clusters (to see spikes vs sustained oscillation)
- a drift estimate on high-confidence frames (slope over time)

## Default Thresholds

Defaults (chosen to tolerate perspective, but still catch obvious bugs):

- `min_present_conf = 0.01` (ignore fully-missing points)
- `min_confidence = 0.35` (baseline median uses high-confidence points)
- `rel_dev_threshold = 0.25` (flag if >25% away from baseline median)
- `min_flagged_frames = 5` (segment is considered “flagged” if ≥5 high-confidence frames violate the threshold)

## Interpretation Guide (Patterns → Likely Root Causes)

- **Large oscillations across many segments**
  - Likely: scaling mismatch (resizing/letterboxing), mixed coordinate spaces (normalized vs pixels), or double-scaling.
- **Spikes isolated to distal joints (wrists/ankles)**
  - Likely: occlusion snaps, identity swaps, background/javelin latch, missing-data frames.
- **Systematic drift across multiple segments**
  - Likely: time-varying geometry mismatch (e.g., inconsistent ROI mapping back to full frame, changing display rect assumptions).

Tip: use **ratio checks** (left vs right upper-arm, forearm, thigh) to reduce perspective effects when camera angle varies strongly.

## Acceptance Criteria

After coordinate/overlay fixes and tracking improvements:

- Most segments show `std_over_median` within a reasonable band (project-specific; expect arms to vary more during throw).
- Only a small fraction of frames exceed the relative deviation threshold, and flagged clusters are rare outside known occlusion moments.
- Crosshair/overlay debug frames show joints remain attached (no repeated “teleporting”).

