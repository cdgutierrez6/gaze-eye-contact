"""Proves the FEATHER invariant of the displacement field: identity when the vector is ~0,
maximum shift near the iris, ~0 shift at the ROI border.
"""

import numpy as np
import pytest

from warp.displacement_field import build_maps


def _identity_grid(height, width):
    ys, xs = np.mgrid[0:height, 0:width]
    return xs.astype(np.float32), ys.astype(np.float32)


def test_identity_when_no_displacement():
    h, w = 40, 60
    xs, ys = _identity_grid(h, w)
    map_x, map_y = build_maps(h, w, iris_x=30, iris_y=20, disp_x=0.0, disp_y=0.0, sigma=10.0)
    # Turning the warp off must not alter a single pixel.
    assert np.array_equal(map_x, xs)
    assert np.array_equal(map_y, ys)


def test_shift_peaks_near_iris_and_vanishes_at_border():
    h, w = 40, 60
    iris_x, iris_y = 30, 20
    disp_x, disp_y = 5.0, -4.0
    sigma = 9.0
    xs, ys = _identity_grid(h, w)
    map_x, map_y = build_maps(h, w, iris_x, iris_y, disp_x, disp_y, sigma)

    shift = np.hypot(map_x - xs, map_y - ys)
    expected_peak = float(np.hypot(disp_x, disp_y))

    center_shift = float(shift[iris_y, iris_x])
    corner_shift = float(shift[0, 0])

    assert center_shift == pytest.approx(expected_peak, rel=0.05)
    assert corner_shift < 0.05
    assert center_shift > corner_shift
