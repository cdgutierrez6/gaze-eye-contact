"""Home of the fade-out invariant AND seam 2 of the smoothing invariant."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import Config
from stability.temporal_filter import TemporalFilter


@dataclass(frozen=True)
class GatedDisplacement:
    """Result of gating one eye's correction vector for one frame."""
    vector: np.ndarray  # (2,) float32 — the smoothed vector actually applied
    is_active: bool      # True => worth warping; False => short-circuit to passthrough


def fade_weight(angle_deg: float, full_deg: float, cutoff_deg: float) -> float:
    """Maxine-style fade-out weight in [0, 1].

    1.0 within the full-correction cone, linear decay to 0.0 at the cutoff, 0.0 beyond.
    Continuous at both knees. This weight multiplies the displacement VECTOR (the
    geometry), never the blend alpha — gating the geometry is what lets the eye slide
    back to its true position without a double-pupil ghost. Proven in
    tests/test_gaze_gate.py.
    """
    angle = abs(angle_deg)
    if cutoff_deg <= full_deg:
        # Degenerate config (no transition band): behave as a hard gate at full_deg.
        return 1.0 if angle <= full_deg else 0.0
    if angle <= full_deg:
        return 1.0
    if angle >= cutoff_deg:
        return 0.0
    return (cutoff_deg - angle) / (cutoff_deg - full_deg)


class GazeGate:
    """Per frame: weight the raw vector by fade_weight(head_angle), then EMA-smooth the
    RESULT. Smoothing AFTER gating makes the fade smooth in time (no "pop" when the head
    crosses the cone edge) with a single filter. Activity is decided on the SMOOTHED
    magnitude, so the CPU short-circuit never cuts off mid-decay. One instance per eye."""

    def __init__(self, config: Config) -> None:
        self._cfg = config
        self._filter = TemporalFilter(config.ema_alpha_gaze)

    def reset(self) -> None:
        self._filter.reset()

    def apply(self, raw_vector: np.ndarray, head_angle_deg: float) -> GatedDisplacement:
        weight = fade_weight(
            head_angle_deg, self._cfg.gaze_cone_full_deg, self._cfg.gaze_cone_cutoff_deg
        )
        gated = np.asarray(raw_vector, dtype=np.float32) * weight
        smoothed = self._filter.update(gated)
        is_active = bool(np.linalg.norm(smoothed) > self._cfg.active_eps_px)
        return GatedDisplacement(vector=smoothed.astype(np.float32), is_active=is_active)
