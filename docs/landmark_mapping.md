# Pose Landmark Mapping (Single Source of Truth)

All pose landmark indexing in this project must go through:

- `javelin_tracker/biomechanics/pose_landmarks.py`

Do **not** hardcode MediaPipe landmark integers (e.g. `11`, `12`, …) in other modules. This prevents silent drift between backend processing, QC heuristics, and the web overlay.

## Coordinate Spaces (Reminder)

MediaPipe returns landmarks typically in **normalized image space** `(x,y) ∈ [0..1]` (Tasks API), but some parts of the pipeline may carry **pixel space** values after conversion. Indexing is invariant across spaces; only the *coordinate values* change.

## Landmark Table (33 Pose Landmarks)

| Index | Name | Meaning | Used In (examples) |
|---:|---|---|---|
| 0 | `nose` | Nose tip | ROI/pose presence checks, debug overlays |
| 1 | `left_eye_inner` | Left eye (inner) | Debug/ROI (rare) |
| 2 | `left_eye` | Left eye | Debug/ROI (rare) |
| 3 | `left_eye_outer` | Left eye (outer) | Debug/ROI (rare) |
| 4 | `right_eye_inner` | Right eye (inner) | Debug/ROI (rare) |
| 5 | `right_eye` | Right eye | Debug/ROI (rare) |
| 6 | `right_eye_outer` | Right eye (outer) | Debug/ROI (rare) |
| 7 | `left_ear` | Left ear | Debug/ROI (rare) |
| 8 | `right_ear` | Right ear | Debug/ROI (rare) |
| 9 | `mouth_left` | Mouth (left corner) | Debug/ROI (rare) |
| 10 | `mouth_right` | Mouth (right corner) | Debug/ROI (rare) |
| 11 | `left_shoulder` | Left shoulder | Skeleton overlay, thorax rotation, symmetry |
| 12 | `right_shoulder` | Right shoulder | Skeleton overlay, shoulder angle, symmetry |
| 13 | `left_elbow` | Left elbow | Skeleton overlay, elbow angle, limb QC |
| 14 | `right_elbow` | Right elbow | Skeleton overlay, elbow angle, limb QC |
| 15 | `left_wrist` | Left wrist | Skeleton overlay, wrist velocity, release-phase cues |
| 16 | `right_wrist` | Right wrist | Skeleton overlay, wrist velocity, release-phase cues |
| 17 | `left_pinky` | Left pinky | Hand/javelin confusion diagnostics (optional) |
| 18 | `right_pinky` | Right pinky | Hand/javelin confusion diagnostics (optional) |
| 19 | `left_index` | Left index finger | Hand/javelin confusion diagnostics (optional) |
| 20 | `right_index` | Right index finger | Hand/javelin confusion diagnostics (optional) |
| 21 | `left_thumb` | Left thumb | Hand/javelin confusion diagnostics (optional) |
| 22 | `right_thumb` | Right thumb | Hand/javelin confusion diagnostics (optional) |
| 23 | `left_hip` | Left hip | Skeleton overlay, hip rotation proxy, COM proxy |
| 24 | `right_hip` | Right hip | Skeleton overlay, hip rotation proxy, COM proxy |
| 25 | `left_knee` | Left knee | Skeleton overlay, symmetry, lower-body timing |
| 26 | `right_knee` | Right knee | Skeleton overlay, symmetry, lower-body timing |
| 27 | `left_ankle` | Left ankle | Skeleton overlay, stride/grounding cues (optional) |
| 28 | `right_ankle` | Right ankle | Skeleton overlay, stride/grounding cues (optional) |
| 29 | `left_heel` | Left heel | Foot stability cues (optional) |
| 30 | `right_heel` | Right heel | Foot stability cues (optional) |
| 31 | `left_foot_index` | Left foot (toe) | Foot stability cues (optional) |
| 32 | `right_foot_index` | Right foot (toe) | Foot stability cues (optional) |

## Javelin-Key Joint Groups

Javelin-focused modules generally operate on these symmetric pairs:

- `shoulders`, `elbows`, `wrists`, `hips`, `knees`, `ankles`

They are exposed as:

- `JAVELIN_JOINT_PAIRS` (name-based)
- `JAVELIN_KEY_JOINTS` (backwards-compatible `(left_idx, right_idx)` mapping used by metrics code)

## How To Use The Mapping In Code

- Use `POSE_LANDMARKS["right_wrist"]` (or `pose_index("right_wrist")`) instead of hardcoded integers.
- Use `SKELETON_EDGES_IDX` for overlays/bone checks rather than defining edge pairs in multiple places.

