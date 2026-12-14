"""The only module that imports MediaPipe. Frame(BGR) -> (478, 2) pixel landmarks | None.

Uses the MediaPipe *Tasks* API (`mediapipe.tasks.python.vision.FaceLandmarker`). The old
`mp.solutions.face_mesh` graph was REMOVED in mediapipe 0.10.x, so the legacy path no longer
imports at all — this adapter is the supported replacement and is pinned in requirements.txt.
The `face_landmarker.task` bundle already emits the refined mesh with iris points, which is
exactly what the gaze estimate depends on (no separate refine flag exists in the Tasks API).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from config import Config

logger = logging.getLogger("eye_contact.detector")

# The refined face_landmarker bundle emits 468 face points + 10 iris points = 478. The gaze
# pipeline indexes the iris centers (468, 473), so a detection shorter than this means the
# wrong/older model bundle was supplied. Named here so the invariant lives in one place.
REFINED_LANDMARK_COUNT = 478


class FaceMeshDetectorError(RuntimeError):
    """The landmarker model could not be loaded (missing/corrupt .task bundle). Raised at
    construction so a bad model path fails fast with a clear message, never per-frame."""


class FaceMeshDetector:
    """Adapter around MediaPipe's Tasks-API FaceLandmarker.

    RunningMode.VIDEO enables cheap frame-to-frame tracking (cheaper than detecting from
    scratch each frame) and requires a strictly increasing timestamp per call, which this
    class synthesizes from a monotonic clock. Encapsulates the graph lifecycle behind a
    context manager so the native resources are always released.
    """

    def __init__(self, config: Config) -> None:
        model_path = config.face_landmarker_model_path
        if not os.path.isfile(model_path):
            raise FaceMeshDetectorError(
                f"Face landmarker model not found at {model_path!r}. Place the official "
                "'face_landmarker.task' bundle there (see the README)."
            )
        try:
            options = vision.FaceLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=config.min_detection_confidence,
                min_face_presence_confidence=config.min_presence_confidence,
                min_tracking_confidence=config.min_tracking_confidence,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:  # graph build / model-parse errors surface here
            raise FaceMeshDetectorError(
                f"Could not initialize the face landmarker from {model_path!r}: {exc}"
            ) from exc

        self._start_ns = time.monotonic_ns()
        self._last_timestamp_ms = -1
        self._warned_short_mesh = False  # so a wrong bundle logs once, never per frame

    def _next_timestamp_ms(self) -> int:
        """A strictly increasing timestamp in ms, derived from real elapsed time.

        VIDEO mode rejects a non-increasing timestamp, and two frames can land in the same
        millisecond, so we floor to the previous value + 1 whenever the clock has not moved.
        """
        elapsed_ms = (time.monotonic_ns() - self._start_ns) // 1_000_000
        timestamp = max(int(elapsed_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp
        return timestamp

    def detect(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Return (478, 2) float32 pixel coordinates, or None when no face is present."""
        # MediaPipe expects an RGB mp.Image; cvtColor yields the contiguous uint8 buffer it needs.
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())
        if not result.face_landmarks:
            return None

        landmarks = result.face_landmarks[0]  # normalized (x, y, z) in [0, 1]
        if len(landmarks) < REFINED_LANDMARK_COUNT:
            # Wrong/unrefined bundle: the iris indices the warp needs are absent. Disable
            # correction (return None => passthrough) and warn ONCE, rather than let the
            # downstream iris index raise per frame and flood the log with tracebacks.
            if not self._warned_short_mesh:
                logger.warning(
                    "Model returned %d landmarks (< %d): no iris points, correction disabled. "
                    "Use the refined 'face_landmarker.task' bundle.",
                    len(landmarks), REFINED_LANDMARK_COUNT,
                )
                self._warned_short_mesh = True
            return None

        h, w = frame_bgr.shape[:2]
        points = np.empty((len(landmarks), 2), dtype=np.float32)
        for i, landmark in enumerate(landmarks):
            points[i, 0] = landmark.x * w
            points[i, 1] = landmark.y * h
        return points

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FaceMeshDetector":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
