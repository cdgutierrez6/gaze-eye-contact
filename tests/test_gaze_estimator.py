"""Proves the head-pose ROBUSTNESS invariant of the gaze estimator:

- A frontal face resolves to a near-zero off-axis angle (the happy path actually works).
- Degenerate landmarks make cv2.solvePnP RAISE cv2.error (not return solved=False). The
  estimator must swallow that and return the cutoff angle, so the gate fades correction out
  instead of the exception bubbling to the runner as a hard passthrough + a per-frame
  traceback at 30 fps.
"""

import cv2
import numpy as np

from config import Config
from vision.gaze_estimator import GazeEstimator, _MODEL_LANDMARK_IDS, _MODEL_POINTS

_FRAME_SHAPE = (480, 640, 3)


def _landmarks_from_pose(rotation_vec, translation_vec):
    """Project the canonical model with a known pose, using the SAME pinhole the estimator
    assumes internally, and scatter the 6 image points into a full (478, 2) landmark array.
    """
    frame_h, frame_w = _FRAME_SHAPE[0], _FRAME_SHAPE[1]
    camera_matrix = np.array([
        [frame_w, 0.0, frame_w / 2.0],
        [0.0, frame_w, frame_h / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    image_points, _ = cv2.projectPoints(
        _MODEL_POINTS, np.asarray(rotation_vec, dtype=np.float64),
        np.asarray(translation_vec, dtype=np.float64), camera_matrix,
        np.zeros((4, 1), dtype=np.float64),
    )
    landmarks = np.zeros((478, 2), dtype=np.float32)
    for point_id, projected in zip(_MODEL_LANDMARK_IDS, image_points.reshape(-1, 2)):
        landmarks[point_id] = projected.astype(np.float32)
    return landmarks


def test_frontal_face_gives_near_zero_angle():
    cfg = Config()
    estimator = GazeEstimator(cfg)
    landmarks = _landmarks_from_pose(rotation_vec=[0.0, 0.0, 0.0],
                                     translation_vec=[0.0, 0.0, 500.0])
    angle = estimator.head_angle_deg(landmarks, _FRAME_SHAPE)
    assert angle < 1.0  # facing the camera => essentially on-axis


def test_degenerate_landmarks_return_cutoff_instead_of_raising():
    cfg = Config()
    estimator = GazeEstimator(cfg)
    # Non-finite image points make solvePnP raise cv2.error (verified against OpenCV 5.0).
    landmarks = np.full((478, 2), np.inf, dtype=np.float32)

    # Must NOT raise, and must degrade to the cutoff so the gate fades correction out.
    angle = estimator.head_angle_deg(landmarks, _FRAME_SHAPE)
    assert angle == cfg.gaze_cone_cutoff_deg


def test_solvepnp_actually_raises_on_this_input():
    """Guards the test above: if a future OpenCV stops raising here, this fails so we notice
    the degenerate-path test is no longer exercising the except branch it claims to."""
    camera_matrix = np.array([[640, 0, 320], [0, 640, 240], [0, 0, 1]], dtype=np.float64)
    image_points = np.full((6, 2), np.inf, dtype=np.float64)
    raised = False
    try:
        cv2.solvePnP(_MODEL_POINTS, image_points, camera_matrix,
                     np.zeros((4, 1), dtype=np.float64), flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        raised = True
    assert raised
