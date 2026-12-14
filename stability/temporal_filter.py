"""The single home of the "do-not-jitter" invariant."""

from __future__ import annotations

from typing import Optional

import numpy as np


class TemporalFilter:
    """Exponential Moving Average (EMA):  state <- state + alpha * (measurement - state).

    Chosen over an alpha-beta tracker on purpose: a first-order EMA converges
    MONOTONICALLY (no velocity term => no overshoot, no oscillation), which is exactly
    what "the eyes must not tremble" requires. The invariant is proven in
    tests/test_temporal_filter.py, not asserted in a comment.

    Generic over the SHAPE of the value: it smooths a scalar, a 2-vector, or the whole
    (N, 2) landmark array with the same code. State is lazily seeded from the first
    measurement so no arbitrary start value pulls the output.
    """

    def __init__(self, alpha: float) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"EMA alpha must be in (0, 1], got {alpha}")
        self._alpha = float(alpha)
        self._state: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Forget the state (e.g. when the face is lost and later re-acquired)."""
        self._state = None

    def update(self, measurement: np.ndarray) -> np.ndarray:
        value = np.asarray(measurement, dtype=np.float32)
        if self._state is None or self._state.shape != value.shape:
            # First sample — or the shape changed — seeds the state directly.
            self._state = value.copy()
        else:
            self._state = self._state + self._alpha * (value - self._state)
        return self._state.copy()

    @property
    def value(self) -> Optional[np.ndarray]:
        return None if self._state is None else self._state.copy()
