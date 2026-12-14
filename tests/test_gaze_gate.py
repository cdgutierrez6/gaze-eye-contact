"""Proves the FADE-OUT invariant: full correction inside the cone, a monotone decay in the
transition band, and zero correction at/beyond the cutoff — with no discontinuity.
"""

import numpy as np
import pytest

from config import Config
from stability.gaze_gate import GazeGate, fade_weight

_FULL = 15.0
_CUTOFF = 27.0


def test_full_weight_inside_cone():
    assert fade_weight(0.0, _FULL, _CUTOFF) == 1.0
    assert fade_weight(_FULL, _FULL, _CUTOFF) == 1.0
    assert fade_weight(-10.0, _FULL, _CUTOFF) == 1.0  # magnitude => sign-independent


def test_zero_weight_at_and_beyond_cutoff():
    assert fade_weight(_CUTOFF, _FULL, _CUTOFF) == 0.0
    assert fade_weight(_CUTOFF + 10.0, _FULL, _CUTOFF) == 0.0


def test_monotone_decay_in_transition_band():
    angles = np.linspace(_FULL, _CUTOFF, 50)
    weights = [fade_weight(a, _FULL, _CUTOFF) for a in angles]
    for earlier, later in zip(weights, weights[1:]):
        assert later <= earlier + 1e-9
    midpoint = fade_weight((_FULL + _CUTOFF) / 2.0, _FULL, _CUTOFF)
    assert midpoint == pytest.approx(0.5, abs=1e-6)


def test_no_discontinuity_at_knees():
    eps = 1e-3
    assert abs(fade_weight(_FULL + eps, _FULL, _CUTOFF) - 1.0) < 1e-2
    assert abs(fade_weight(_CUTOFF - eps, _FULL, _CUTOFF) - 0.0) < 1e-2


def test_gated_vector_fades_to_zero_at_large_angle():
    cfg = Config()
    gate = GazeGate(cfg)
    raw = np.array([6.0, -4.0], dtype=np.float32)
    big_angle = cfg.gaze_cone_cutoff_deg + 15.0
    result = None
    for _ in range(200):
        result = gate.apply(raw, big_angle)
    assert np.linalg.norm(result.vector) < cfg.active_eps_px
    assert result.is_active is False


def test_gated_vector_survives_inside_cone():
    cfg = Config()
    gate = GazeGate(cfg)
    raw = np.array([6.0, -4.0], dtype=np.float32)
    result = None
    for _ in range(200):
        result = gate.apply(raw, 0.0)
    assert np.allclose(result.vector, raw, atol=1e-2)
    assert result.is_active is True
