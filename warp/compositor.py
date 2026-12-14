"""Feather-blends the warped patch back into the frame over an elliptical gaussian mask,
touching ONLY the ROI.
"""

from __future__ import annotations

import numpy as np

from config import Config
from vision.eye_region import EyeGeometry


class Compositor:
    """out = bg * (1 - m) + warp * m, with m an elliptical gaussian mask in [0, 1] centered
    on the iris.

    Identity contract: if warped == the original ROI, the frame is left BYTE-for-byte
    unchanged. Algebraically bg*(1-m) + bg*m = bg for any m, but that only survives the
    round-trip back to uint8 because we round to nearest (np.rint) instead of truncating:
    a plain .astype(uint8) floors 254.9999 -> 254 and shifts a few pixels every frame, which
    on a static face reads as shimmer — the exact 'no tremble' the design forbids. Proven in
    tests/test_compositor.py.
    """

    def __init__(self, config: Config) -> None:
        self._cfg = config

    def blend_into(self, frame: np.ndarray, warped_patch: np.ndarray,
                   geom: EyeGeometry) -> None:
        x, y, w, h = geom.bbox
        semi_x = max(self._cfg.mask_half_width_fraction * w, 1.0)
        semi_y = max(self._cfg.mask_half_height_fraction * h, 1.0)
        center_x = float(geom.iris_center_local[0])
        center_y = float(geom.iris_center_local[1])
        feather = self._cfg.mask_feather

        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        elliptical_dist = ((xs - center_x) / semi_x) ** 2 + ((ys - center_y) / semi_y) ** 2
        mask = np.clip(np.exp(-elliptical_dist / (2.0 * feather * feather)), 0.0, 1.0)
        mask = mask[:, :, np.newaxis]

        roi = frame[y:y + h, x:x + w].astype(np.float32)
        blended = roi * (1.0 - mask) + warped_patch.astype(np.float32) * mask
        # Round to nearest (not truncate) so warped == roi is a true no-op — see class docstring.
        frame[y:y + h, x:x + w] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
