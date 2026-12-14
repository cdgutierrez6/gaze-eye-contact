"""Proves the NO-TREMBLE invariant of the EMA primitive."""

import numpy as np
import pytest

from stability.temporal_filter import TemporalFilter


def test_constant_input_converges_to_constant():
    f = TemporalFilter(alpha=0.3)
    f.update(np.array([0.0, 0.0], dtype=np.float32))  # seed away from the target
    target = np.array([5.0, -2.0], dtype=np.float32)
    out = None
    for _ in range(200):
        out = f.update(target)
    assert np.allclose(out, target, atol=1e-3)


def test_step_response_is_monotone_without_overshoot():
    f = TemporalFilter(alpha=0.25)
    f.update(np.array([0.0], dtype=np.float32))  # start at 0
    target = 10.0
    previous = 0.0
    for _ in range(100):
        current = float(f.update(np.array([target], dtype=np.float32))[0])
        assert current >= previous - 1e-6      # monotonically increasing
        assert current <= target + 1e-6        # never overshoots (bounded overshoot = 0)
        previous = current
    assert previous == pytest.approx(target, abs=1e-2)


def test_output_variance_not_greater_than_input():
    rng = np.random.default_rng(42)
    noisy = (3.0 + rng.normal(0.0, 1.0, size=2000)).astype(np.float32)
    f = TemporalFilter(alpha=0.2)
    outputs = [float(f.update(np.array([x], dtype=np.float32))[0]) for x in noisy]
    warm = 100  # discard the warm-up transient before comparing variance
    assert np.var(outputs[warm:]) < np.var(noisy[warm:])


def test_shape_change_reseeds_state():
    f = TemporalFilter(alpha=0.5)
    f.update(np.zeros((3, 2), dtype=np.float32))
    reseeded = f.update(np.array([7.0, 8.0], dtype=np.float32))  # face re-acquired => new shape
    assert np.array_equal(reseeded, np.array([7.0, 8.0], dtype=np.float32))


def test_rejects_invalid_alpha():
    with pytest.raises(ValueError):
        TemporalFilter(alpha=0.0)
    with pytest.raises(ValueError):
        TemporalFilter(alpha=1.5)
