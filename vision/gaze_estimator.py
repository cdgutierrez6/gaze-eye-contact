"""Turns stabilized landmarks into (a) a per-eye pixel correction vector and (b) a single
head off-axis angle. Knows nothing about cv2.remap or the output — pure estimation.
"""

from __future__ import annotations

import cv2
import numpy as np

from config import Config
from vision.eye_region import (
    CHIN,
    EyeGeometry,
    LEFT_EYE_OUTER_CORNER,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    NOSE_TIP,
    RIGHT_EYE_OUTER_CORNER,
)

# Canonical 3D face model (mm), paired 1:1 with the 2D landmarks in _MODEL_LANDMARK_IDS.
# Only the AXES matter here (we derive a single off-axis angle), not the absolute scale.
_MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),       # nose tip
    (0.0, -63.6, -12.5),   # chin
    (-43.3, 32.7, -26.0),  # right eye outer corner
    (43.3, 32.7, -26.0),   # left eye outer corner
    (-28.9, -28.9, -24.1),  # right mouth corner
    (28.9, -28.9, -24.1),  # left mouth corner
], dtype=np.float64)

_MODEL_LANDMARK_IDS = (
    NOSE_TIP, CHIN, RIGHT_EYE_OUTER_CORNER, LEFT_EYE_OUTER_CORNER, MOUTH_LEFT, MOUTH_RIGHT,
)


class GazeEstimator:
    def __init__(self, config: Config) -> None:
        self._cfg = config
        self._target_norm = np.array(
            [config.target_offset_x_norm, config.target_offset_y_norm], dtype=np.float32)
        self._gain = np.array([config.horizontal_gain, config.vertical_gain], dtype=np.float32)

    def correction_vector(self, geom: EyeGeometry) -> np.ndarray:
        """Vector (dx, dy) in pixels by which the iris CONTENT should move to look toward
        the camera.

        Pulls the iris to the "camera-looking" position (horizontally centered, slightly
        up because the camera sits above the screen), scaled by gaze_strength and per-axis
        gain, then capped so a large offset never produces an uncanny warp. When the iris
        is already at that position the correction is ~0, so a genuine camera-look is not
        over-warped.
        """
        target_abs = geom.eye_center_abs + self._target_norm * geom.eye_width
        raw = (target_abs - geom.iris_center_abs) * self._gain * self._cfg.gaze_strength

        max_disp = self._cfg.max_displacement_fraction * geom.eye_width
        magnitude = float(np.linalg.norm(raw))
        if magnitude > max_disp > 0.0:
            raw = raw * (max_disp / magnitude)
        return raw.astype(np.float32)

    def head_angle_deg(self, landmarks: np.ndarray, frame_shape) -> float:
        """Off-axis angle (degrees) between the camera axis and the face-forward axis:
        0 = facing the camera, growing with any yaw or pitch.

        Derived from a single scalar (|R[2,2]| = cosine of that angle) to sidestep
        Euler-angle wraparound/sign ambiguity entirely. Any failure to solve — whether
        solvePnP returns solved=False OR raises cv2.error on degenerate landmarks (heavy
        glasses glare, extreme profile) — degrades to the cutoff angle, so the gate fades
        correction OUT instead of the exception killing correction for the frame and
        flooding the log with a traceback at 30 fps.
        """
        frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
        image_points = landmarks[list(_MODEL_LANDMARK_IDS)].astype(np.float64)

        focal = float(frame_w)  # rough pinhole; only the ANGLE is used, not metric depth
        camera_matrix = np.array([
            [focal, 0.0, frame_w / 2.0],
            [0.0, focal, frame_h / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        no_distortion = np.zeros((4, 1), dtype=np.float64)

        try:
            solved, rotation_vector, _ = cv2.solvePnP(
                _MODEL_POINTS, image_points, camera_matrix, no_distortion,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        except cv2.error:
            # Degenerate landmarks make solvePnP raise rather than return solved=False.
            return self._cfg.gaze_cone_cutoff_deg
        if not solved:
            return self._cfg.gaze_cone_cutoff_deg

        rotation, _ = cv2.Rodrigues(rotation_vector)
        cos_off_axis = float(np.clip(abs(rotation[2, 2]), 0.0, 1.0))
        return float(np.degrees(np.arccos(cos_off_axis)))
