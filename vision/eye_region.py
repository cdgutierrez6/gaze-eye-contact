"""Single source of truth for MediaPipe FaceMesh eye/iris indices, and the per-eye geometry
derived from them. Consumed by the gaze estimator, the warper and the compositor so the
index lists exist in exactly one place.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

# --- MediaPipe FaceMesh landmark indices (the refined face_landmarker mesh includes the iris) ---
# Names describe the SUBJECT's anatomy. "RIGHT" = the subject's right eye.

# Eye contour rings — used only to bound the ROI.
RIGHT_EYE_CONTOUR: Tuple[int, ...] = (33, 7, 163, 144, 145, 153, 154, 155, 133,
                                      173, 157, 158, 159, 160, 161, 246)
LEFT_EYE_CONTOUR: Tuple[int, ...] = (362, 382, 381, 380, 374, 373, 390, 249, 263,
                                     466, 388, 387, 386, 385, 384, 398)

# Eye corners — define the eye center and eye width (the natural scale of each eye).
RIGHT_EYE_INNER_CORNER = 133
RIGHT_EYE_OUTER_CORNER = 33
LEFT_EYE_INNER_CORNER = 362
LEFT_EYE_OUTER_CORNER = 263

# Iris centers — present only in the refined mesh (478 landmarks).
RIGHT_IRIS_CENTER = 468
LEFT_IRIS_CENTER = 473

# Head-pose landmarks (subset used by solvePnP in the gaze estimator).
NOSE_TIP = 1
CHIN = 152
MOUTH_LEFT = 61
MOUTH_RIGHT = 291

EYE_SIDES: Tuple[str, ...] = ("right", "left")


@dataclass(frozen=True)
class EyeGeometry:
    """Everything the warp pipeline needs about one eye, in a single immutable value.
    Absolute coordinates are frame pixels; *_local are relative to the ROI top-left."""
    side: str
    bbox: Tuple[int, int, int, int]  # x, y, w, h — clamped to the frame, always non-empty
    iris_center_abs: np.ndarray      # (2,) float32, frame pixels
    iris_center_local: np.ndarray    # (2,) float32, ROI-local pixels
    eye_center_abs: np.ndarray       # (2,) float32, frame pixels
    eye_width: float                 # px, distance between the eye corners


def _indices(side: str) -> Tuple[Sequence[int], int, int, int]:
    if side == "right":
        return RIGHT_EYE_CONTOUR, RIGHT_EYE_INNER_CORNER, RIGHT_EYE_OUTER_CORNER, RIGHT_IRIS_CENTER
    if side == "left":
        return LEFT_EYE_CONTOUR, LEFT_EYE_INNER_CORNER, LEFT_EYE_OUTER_CORNER, LEFT_IRIS_CENTER
    raise ValueError(f"Unknown eye side: {side!r} (expected one of {EYE_SIDES})")


def eye_geometry(landmarks: np.ndarray, side: str, frame_shape,
                 margin_fraction: float) -> EyeGeometry:
    """Derive the ROI + iris/eye geometry for one eye from stabilized landmarks.

    The ROI comes from the eye CONTOUR plus a margin proportional to eye width, so it
    scales with the face and never clips the eyelids the way a fixed box would.
    """
    contour_idx, inner_idx, outer_idx, iris_idx = _indices(side)
    frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])

    contour = landmarks[list(contour_idx)]                 # (K, 2)
    inner = landmarks[inner_idx]
    outer = landmarks[outer_idx]
    iris = landmarks[iris_idx].astype(np.float32)

    eye_center = ((inner + outer) * 0.5).astype(np.float32)
    eye_width = max(float(np.linalg.norm(outer - inner)), 1.0)  # guard degenerate detections

    margin = margin_fraction * eye_width
    x_min = float(np.min(contour[:, 0])) - margin
    x_max = float(np.max(contour[:, 0])) + margin
    y_min = float(np.min(contour[:, 1])) - margin
    y_max = float(np.max(contour[:, 1])) + margin

    # Clamp to the frame so the ROI is always a valid, non-empty sub-image.
    x0 = int(np.clip(np.floor(x_min), 0, frame_w - 1))
    y0 = int(np.clip(np.floor(y_min), 0, frame_h - 1))
    x1 = int(np.clip(np.ceil(x_max), x0 + 1, frame_w))
    y1 = int(np.clip(np.ceil(y_max), y0 + 1, frame_h))
    w = x1 - x0
    h = y1 - y0

    iris_local = np.array([iris[0] - x0, iris[1] - y0], dtype=np.float32)
    return EyeGeometry(
        side=side,
        bbox=(x0, y0, w, h),
        iris_center_abs=iris.astype(np.float32),
        iris_center_local=iris_local,
        eye_center_abs=eye_center,
        eye_width=eye_width,
    )
