"""Applies the remap to a single eye patch. The heavy pixel work of the whole pipeline
lives here and is bounded to two ~60x40 px ROIs per frame — never the full frame.
"""

from __future__ import annotations

import cv2
import numpy as np


def warp_patch(patch: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Remap only the eye patch. BORDER_REFLECT avoids introducing black edges where a
    sampling coordinate leaves the patch; INTER_LINEAR keeps the iris smooth."""
    return cv2.remap(
        patch, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
