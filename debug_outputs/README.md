## Debug Outputs (Local Only)

This folder stores **local diagnostic artifacts** produced while debugging the biomechanics pipeline (e.g., pose probe JSONL outputs, annotated frames).

Notes:
- Do **not** commit copyrighted videos or large extracted frames.
- The repo `.gitignore` ignores everything under `debug_outputs/` except this README (and a `.gitkeep`).

Common tools that write here:
- `scripts/pose_probe_single_frame.py` → `debug_outputs/pose_probe/<video_stem>/...`

