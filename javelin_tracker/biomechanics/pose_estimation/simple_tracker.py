"""Simple, robust frame-by-frame pose tracker.

This module provides a reliable pose tracking solution that:
1. Uses MediaPipe in IMAGE mode (processes each frame independently)
2. Applies One Euro filter for temporal smoothing
3. Handles occlusions via temporal interpolation

This is designed to be a fallback when VIDEO mode tracking fails.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Lazy import MediaPipe to avoid import errors
_mp = None
_mp_pose = None

# Hold the last good pose for at most this many missed frames, then drop it.
# Longer holds keep decaying confidence on a stale skeleton and look like the
# joints are sliding toward a corner after a detection gap.
_MAX_HOLD_MISS_FRAMES = 2


def _get_mediapipe():
    """Lazy load MediaPipe."""
    global _mp, _mp_pose
    if _mp is None:
        try:
            from javelin_tracker.biomechanics.pose_estimation.pose_detector import (
                configure_mediapipe_runtime,
            )

            configure_mediapipe_runtime()
        except Exception:
            pass
        import mediapipe as mp
        _mp = mp
        _mp_pose = mp.solutions.pose
    return _mp, _mp_pose


LandmarkTuple = Tuple[float, float, float, float]  # (x, y, z, visibility)


@dataclass
class OneEuroFilterState:
    """State for One Euro filter per landmark."""
    x_prev: np.ndarray = field(default_factory=lambda: np.zeros(3))
    dx_prev: np.ndarray = field(default_factory=lambda: np.zeros(3))
    t_prev: float = 0.0
    initialized: bool = False


class SimpleOneEuroFilter:
    """One Euro filter for 3D landmark smoothing.

    Based on: https://cristal.univ-lille.fr/~casiez/1euro/
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.5,
        d_cutoff: float = 1.0,
    ):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.states: Dict[int, OneEuroFilterState] = {}

    def _alpha(self, cutoff: float, dt: float) -> float:
        if dt <= 0:
            return 1.0
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(
        self,
        landmark_idx: int,
        x: np.ndarray,
        t: float,
        confidence: float,
    ) -> np.ndarray:
        """Filter a single landmark position."""
        if landmark_idx not in self.states:
            self.states[landmark_idx] = OneEuroFilterState()

        state = self.states[landmark_idx]

        if not state.initialized:
            # First detection — accept raw position to bootstrap the filter.
            state.x_prev = x.copy()
            state.dx_prev = np.zeros(3)
            state.t_prev = t
            state.initialized = True
            return x.copy()

        if confidence < 0.1:
            # Very low confidence: the raw detection is unreliable (wrong location).
            # Hold the last filtered position instead of jumping to garbage coords.
            # Advance t_prev so dt stays sensible on the next good frame.
            state.t_prev = t
            return state.x_prev.copy()

        dt = max(0.001, t - state.t_prev)

        # Filter derivative
        dx = (x - state.x_prev) / dt
        alpha_d = self._alpha(self.d_cutoff, dt)
        dx_hat = alpha_d * dx + (1 - alpha_d) * state.dx_prev

        # Adaptive cutoff based on speed
        speed = np.linalg.norm(dx_hat)
        cutoff = self.min_cutoff + self.beta * speed

        # Scale smoothing by confidence (low confidence = more smoothing)
        conf_factor = max(0.1, min(1.0, confidence))
        cutoff = cutoff * conf_factor

        # Filter position
        alpha = self._alpha(cutoff, dt)
        x_hat = alpha * x + (1 - alpha) * state.x_prev

        # Update state
        state.x_prev = x_hat.copy()
        state.dx_prev = dx_hat.copy()
        state.t_prev = t

        return x_hat

    def reset(self):
        """Reset all filter states."""
        self.states.clear()


class SimplePoseTracker:
    """Simple, robust frame-by-frame pose tracker.

    Uses MediaPipe Pose in static image mode for maximum reliability,
    with One Euro filter for temporal smoothing.
    """

    def __init__(
        self,
        model_complexity: int = 1,  # Good balance of accuracy and availability
        min_detection_confidence: float = 0.4,  # Lower threshold to catch fast movements
        min_tracking_confidence: float = 0.4,
        smooth: bool = True,
        smooth_min_cutoff: float = 1.8,  # Tuned for javelin (fast arm movements)
        smooth_beta: float = 0.7,  # Higher beta = more responsive to speed changes
    ):
        """Initialize the tracker.

        Args:
            model_complexity: 0, 1, or 2. Higher = more accurate but slower.
                              Default is 1 for good accuracy and wide availability.
            min_detection_confidence: Minimum confidence for detection.
                                      Lower values catch fast movements better.
            min_tracking_confidence: Minimum confidence for tracking.
            smooth: Whether to apply One Euro smoothing.
            smooth_min_cutoff: Min cutoff for One Euro filter (Hz).
                               Higher = less smoothing = faster response.
            smooth_beta: Beta for One Euro filter (speed coefficient).
                         Higher = more responsive during fast movements.
        """
        mp, mp_pose = _get_mediapipe()

        # Preserve init params so reset() can recreate with the same settings.
        self._model_complexity = model_complexity
        self._min_detection_confidence = min_detection_confidence
        self._min_tracking_confidence = min_tracking_confidence

        # Use static_image_mode=False for video (enables tracking)
        # But we'll process frames one by one for reliability
        self.pose = mp_pose.Pose(
            static_image_mode=False,  # Enable tracking between frames
            model_complexity=model_complexity,
            smooth_landmarks=True,  # MediaPipe's built-in smoothing
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self.smooth = smooth
        self.filter = SimpleOneEuroFilter(
            min_cutoff=smooth_min_cutoff,
            beta=smooth_beta,
        ) if smooth else None

        self.frame_count = 0
        self.fps = 30.0
        self._last_landmarks: Optional[List[LandmarkTuple]] = None
        self._miss_streak = 0

    def set_fps(self, fps: float):
        """Set the video FPS for proper timing."""
        self.fps = max(1.0, fps)

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: Optional[int] = None,
    ) -> List[LandmarkTuple]:
        """Process a single frame and return 33 landmarks.

        Args:
            frame: BGR image (numpy array)
            frame_idx: Optional frame index for timing

        Returns:
            List of 33 (x, y, z, visibility) tuples in normalized coords.
        """
        if frame is None or frame.size == 0:
            return self._empty_landmarks()

        # CLAHE contrast enhancement — improves detection in low-contrast frames
        # and fast-motion blur common in javelin throw footage.
        try:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        except Exception:
            enhanced = frame

        # Convert BGR to RGB
        rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)

        # Process with MediaPipe
        results = self.pose.process(rgb)

        # Extract landmarks
        if results.pose_landmarks is None:
            logger.debug("Frame %s: No pose detected", frame_idx or self.frame_count)
            self._miss_streak += 1
            # Hold previous landmarks briefly so a 1-2 frame blink does not
            # drop the skeleton, then emit empty joints (conf=0) and reset
            # the filter so we do not interpolate toward a corner.
            if self._last_landmarks is not None and self._miss_streak <= _MAX_HOLD_MISS_FRAMES:
                decay = 0.5 ** self._miss_streak
                return [(x, y, z, v * decay) for x, y, z, v in self._last_landmarks]
            if self.filter is not None:
                self.filter.reset()
            self._last_landmarks = None
            return self._empty_landmarks()

        landmarks: List[LandmarkTuple] = []
        t = (frame_idx or self.frame_count) / self.fps
        resumed_after_gap = self._miss_streak > _MAX_HOLD_MISS_FRAMES
        if resumed_after_gap and self.filter is not None:
            self.filter.reset()
        self._miss_streak = 0

        for idx, lm in enumerate(results.pose_landmarks.landmark):
            x, y, z = float(lm.x), float(lm.y), float(lm.z)
            visibility = float(lm.visibility)

            # Apply One Euro smoothing if enabled
            if self.smooth and self.filter is not None:
                pos = np.array([x, y, z])
                smoothed = self.filter.filter(idx, pos, t, visibility)
                x, y, z = float(smoothed[0]), float(smoothed[1]), float(smoothed[2])

            landmarks.append((x, y, z, visibility))

        self.frame_count += 1
        self._last_landmarks = landmarks

        logger.debug(
            "Frame %s: Detected %d landmarks with avg visibility %.2f",
            frame_idx or self.frame_count - 1,
            len(landmarks),
            sum(lm[3] for lm in landmarks) / len(landmarks),
        )

        return landmarks

    def _empty_landmarks(self) -> List[LandmarkTuple]:
        """Return 33 empty landmarks."""
        return [(0.0, 0.0, 0.0, 0.0) for _ in range(33)]

    def reset(self):
        """Reset the tracker state."""
        self.frame_count = 0
        self._last_landmarks = None
        self._miss_streak = 0
        if self.filter is not None:
            self.filter.reset()
        # Reset MediaPipe by recreating with the original init parameters.
        mp, mp_pose = _get_mediapipe()
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=self._model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=self._min_detection_confidence,
            min_tracking_confidence=self._min_tracking_confidence,
        )

    def close(self):
        """Release resources."""
        if hasattr(self, 'pose') and self.pose is not None:
            self.pose.close()


def process_video(
    video_path: str | Path,
    output_callback=None,
    progress_callback=None,
) -> Dict:
    """Process a video file and extract pose landmarks for each frame.

    Args:
        video_path: Path to video file
        output_callback: Called with (frame_idx, landmarks) for each frame
        progress_callback: Called with (current_frame, total_frames)

    Returns:
        Dict with processing statistics
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    tracker = SimplePoseTracker()
    tracker.set_fps(fps)

    all_landmarks = []
    frames_with_pose = 0
    frame_idx = 0

    logger.info("Processing video: %s (%d frames at %.1f fps)", video_path.name, total_frames, fps)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        landmarks = tracker.process_frame(frame, frame_idx)
        all_landmarks.append(landmarks)

        # Count frames with valid pose
        avg_vis = sum(lm[3] for lm in landmarks) / len(landmarks)
        if avg_vis > 0.3:
            frames_with_pose += 1

        if output_callback:
            output_callback(frame_idx, landmarks)

        if progress_callback:
            progress_callback(frame_idx + 1, total_frames)

        frame_idx += 1

    cap.release()
    tracker.close()

    return {
        "total_frames": frame_idx,
        "frames_with_pose": frames_with_pose,
        "fps": fps,
        "landmarks": all_landmarks,
    }


# Test function
def test_tracker():
    """Test the simple tracker with a webcam or video file."""
    import sys

    source = 0  # Webcam
    if len(sys.argv) > 1:
        source = sys.argv[1]

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Failed to open: {source}")
        return

    tracker = SimplePoseTracker()
    frame_idx = 0

    print("Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        landmarks = tracker.process_frame(frame, frame_idx)

        # Draw landmarks
        h, w = frame.shape[:2]
        for i, (x, y, z, v) in enumerate(landmarks):
            if v > 0.3:
                px, py = int(x * w), int(y * h)
                color = (0, 255, 0) if v > 0.7 else (0, 255, 255) if v > 0.5 else (0, 0, 255)
                cv2.circle(frame, (px, py), 4, color, -1)

        # Show frame count and FPS
        cv2.putText(frame, f"Frame: {frame_idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("Simple Pose Tracker", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    tracker.close()


if __name__ == "__main__":
    test_tracker()
