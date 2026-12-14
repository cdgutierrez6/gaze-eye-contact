"""Pure/numpy construction of the cv2.remap coordinate maps for one eye ROI."""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import numpy as np


@lru_cache(maxsize=8)
def _base_grid(height: int, width: int) -> Tuple[np.ndarray, np.ndarray]:
    """Cached identity coordinate grids (xs, ys) for a ROI size.

    Read-only: callers build new arrays from these and never mutate them. Only a handful
    of distinct ROI sizes occur per session, so the cache stays tiny while avoiding a
    fresh mgrid allocation on every frame.
    """
    ys, xs = np.mgrid[0:height, 0:width]
    xs = xs.astype(np.float32)
    ys = ys.astype(np.float32)
    xs.setflags(write=False)
    ys.setflags(write=False)
    return xs, ys


def build_maps(height: int, width: int, iris_x: float, iris_y: float,
               disp_x: float, disp_y: float, sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    """Build (map_x, map_y) describing a localized gaussian translation of the eye:

        output(p) = input(p - disp * w(p)),   w(p) = exp(-|p - iris|^2 / (2 * sigma^2))

    w peaks (= 1) at the iris and decays to ~0 at the ROI border, so only the iris disk is
    dragged while the eyelids and corners stay put. When disp ~ 0 the maps are the EXACT
    identity grid, so turning the warp off cannot alter a single pixel. Both properties are
    proven in tests/test_displacement_field.py.
    """
    xs, ys = _base_grid(int(height), int(width))
    safe_sigma = max(float(sigma), 1e-3)
    dx2 = (xs - float(iris_x)) ** 2
    dy2 = (ys - float(iris_y)) ** 2
    weight = np.exp(-(dx2 + dy2) / (2.0 * safe_sigma * safe_sigma))

    map_x = xs - float(disp_x) * weight
    map_y = ys - float(disp_y) * weight
    return map_x.astype(np.float32), map_y.astype(np.float32)
