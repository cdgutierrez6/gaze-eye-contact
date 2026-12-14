"""Application layer: correct ONE frame, no IO."""

from __future__ import annotations

from typing import Dict

import numpy as np

from config import Config
from stability.gaze_gate import GazeGate
from stability.landmark_stabilizer import LandmarkStabilizer
from vision.eye_region import EYE_SIDES, eye_geometry
from vision.face_mesh_detector import FaceMeshDetector
from vision.gaze_estimator import GazeEstimator
from warp.compositor import Compositor
from warp.displacement_field import build_maps
from warp.eye_warper import warp_patch


class FrameProcessor:
    """Orchestrates detect -> stabilize -> estimate -> gate -> (short-circuit) -> warp ->
    compose for a single frame. Returns the input frame untouched (passthrough) whenever
    there is no face or the gate is inactive for both eyes, so the absence of a correction
    costs only detection and never crashes."""

    def __init__(self, config: Config, detector: FaceMeshDetector) -> None:
        self._cfg = config
        self._detector = detector
        self._stabilizer = LandmarkStabilizer(config.ema_alpha_landmarks)
        self._estimator = GazeEstimator(config)
        self._compositor = Compositor(config)
        # One gate per eye: each keeps its own EMA state for the fade.
        self._gates: Dict[str, GazeGate] = {side: GazeGate(config) for side in EYE_SIDES}

    def process(self, frame: np.ndarray) -> np.ndarray:
        landmarks = self._detector.detect(frame)
        if landmarks is None:
            # Face lost: drop temporal state so a re-acquired face does not blend with stale data.
            self._reset_state()
            return frame

        landmarks = self._stabilizer.stabilize(landmarks)
        head_angle = self._estimator.head_angle_deg(landmarks, frame.shape)

        corrected = frame  # copy lazily — only if at least one eye is actually warped
        for side in EYE_SIDES:
            geom = eye_geometry(landmarks, side, frame.shape, self._cfg.roi_margin_fraction)
            raw_vector = self._estimator.correction_vector(geom)
            gated = self._gates[side].apply(raw_vector, head_angle)
            if not gated.is_active:
                continue

            if corrected is frame:
                corrected = frame.copy()

            x, y, w, h = geom.bbox
            sigma = self._cfg.feather_sigma_fraction * geom.eye_width
            map_x, map_y = build_maps(
                h, w,
                float(geom.iris_center_local[0]), float(geom.iris_center_local[1]),
                float(gated.vector[0]), float(gated.vector[1]),
                sigma,
            )
            # Read the source patch from the ORIGINAL frame; write the blend into `corrected`.
            patch = frame[y:y + h, x:x + w]
            warped = warp_patch(patch, map_x, map_y)
            self._compositor.blend_into(corrected, warped, geom)

        return corrected

    def _reset_state(self) -> None:
        self._stabilizer.reset()
        for gate in self._gates.values():
            gate.reset()
