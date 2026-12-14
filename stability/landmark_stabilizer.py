"""Seam 1 of the smoothing invariant."""

from __future__ import annotations

import numpy as np

from stability.temporal_filter import TemporalFilter


class LandmarkStabilizer:
    """De-jitters the raw landmark array each frame so the eye ROI and iris center do
    not vibrate BEFORE gaze is estimated. Wraps one EMA over the full (N, 2) array."""

    def __init__(self, alpha: float) -> None:
        self._filter = TemporalFilter(alpha)

    def reset(self) -> None:
        self._filter.reset()

    def stabilize(self, landmarks: np.ndarray) -> np.ndarray:
        return self._filter.update(landmarks)
