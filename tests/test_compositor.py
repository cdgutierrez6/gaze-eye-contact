"""Proves the COMPOSITOR invariants:

1. Identity — when the warped patch equals the ROI, the frame is left BYTE-for-byte
   unchanged. This is the invariant a truncating uint8 cast silently broke (a few pixels
   flipped every frame => shimmer on a static face). Rounding to nearest restores it.
2. Feather — the elliptical mask is full (=1) at the iris and decays smoothly toward the
   ROI border, so the warped eye blends in with no hard seam.
"""

import numpy as np

from config import Config
from vision.eye_region import EyeGeometry
from warp.compositor import Compositor


def _geometry(bbox, iris_local):
    """Build the minimal EyeGeometry the compositor reads (bbox + iris_center_local).

    The other fields are filled with plausible values; the compositor does not use them,
    but EyeGeometry is frozen and requires them.
    """
    x, y, w, h = bbox
    return EyeGeometry(
        side="right",
        bbox=bbox,
        iris_center_abs=np.array([x + iris_local[0], y + iris_local[1]], dtype=np.float32),
        iris_center_local=np.array(iris_local, dtype=np.float32),
        eye_center_abs=np.array([x + w / 2.0, y + h / 2.0], dtype=np.float32),
        eye_width=float(w),
    )


def test_identity_is_byte_for_byte_when_warp_equals_roi():
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(80, 120, 3), dtype=np.uint8)
    before = frame.copy()

    bbox = (20, 15, 60, 40)
    x, y, w, h = bbox
    geom = _geometry(bbox, iris_local=(w / 2.0, h / 2.0))
    warped = frame[y:y + h, x:x + w].copy()  # identical content => must be a no-op

    Compositor(Config()).blend_into(frame, warped, geom)

    # Not "close" — exactly equal, everywhere. A truncating cast fails this test.
    assert np.array_equal(frame, before)


def test_mask_is_full_at_iris_and_decays_to_border():
    bg_value, warp_value = 100, 200
    frame = np.full((80, 120, 3), bg_value, dtype=np.uint8)

    bbox = (20, 15, 60, 40)
    x, y, w, h = bbox
    iris_x, iris_y = w // 2, h // 2
    geom = _geometry(bbox, iris_local=(iris_x, iris_y))
    warped = np.full((h, w, 3), warp_value, dtype=np.uint8)

    Compositor(Config()).blend_into(frame, warped, geom)
    roi = frame[y:y + h, x:x + w]

    # At the iris the mask is exactly 1 => the pixel becomes the full warped value.
    assert int(roi[iris_y, iris_x, 0]) == warp_value
    # At the corner the mask is small => the pixel stays close to the background.
    assert int(roi[0, 0, 0]) < 150
    assert int(roi[0, 0, 0]) > bg_value
    # Moving from the border toward the iris along a row, the blend rises monotonically
    # (the mask decays smoothly, no seam). Integer rounding may create plateaus => <=.
    row = roi[iris_y, 0:iris_x + 1, 0].astype(int)
    assert all(later >= earlier for earlier, later in zip(row, row[1:]))
