"""Verification output: original vs corrected side by side with an FPS overlay, so the
effect (and the measured frame rate) can be checked without OBS. ESC or q quits.
"""

from __future__ import annotations

import cv2
import numpy as np

from output.frame_sink import FrameSink

_ESC_KEY = 27
_QUIT_KEYS = (_ESC_KEY, ord("q"))
_OVERLAY_COLOR = (0, 255, 0)  # BGR green
_FONT = cv2.FONT_HERSHEY_SIMPLEX


class PreviewSink(FrameSink):
    # The side-by-side is 2x the capture width (2560 px at 720p), which overflows a laptop
    # screen with the default auto-sized window. Cap the initial window width and let the
    # user resize, so the mode whose whole purpose is *seeing* the effect actually fits.
    _MAX_WINDOW_WIDTH = 1600

    def __init__(self, window_name: str = "Eye-Contact  |  ORIGINAL (left)  vs  CORRECTED (right)") -> None:
        self._window = window_name
        self._window_ready = False

    def _ensure_window(self, combined_w: int, combined_h: int) -> None:
        if self._window_ready:
            return
        cv2.namedWindow(self._window, cv2.WINDOW_NORMAL)
        if combined_w > self._MAX_WINDOW_WIDTH:
            scale = self._MAX_WINDOW_WIDTH / combined_w
            cv2.resizeWindow(self._window, self._MAX_WINDOW_WIDTH, int(combined_h * scale))
        self._window_ready = True

    def send(self, original: np.ndarray, corrected: np.ndarray, fps: float) -> bool:
        combined = np.hstack((original, corrected))
        self._ensure_window(combined.shape[1], combined.shape[0])
        bottom = original.shape[0] - 16
        cv2.putText(combined, f"FPS: {fps:5.1f}", (12, 30), _FONT, 0.8, _OVERLAY_COLOR, 2, cv2.LINE_AA)
        cv2.putText(combined, "ORIGINAL", (12, bottom), _FONT, 0.6, _OVERLAY_COLOR, 2, cv2.LINE_AA)
        cv2.putText(combined, "CORRECTED", (original.shape[1] + 12, bottom),
                    _FONT, 0.6, _OVERLAY_COLOR, 2, cv2.LINE_AA)
        cv2.imshow(self._window, combined)
        key = cv2.waitKey(1) & 0xFF
        return key not in _QUIT_KEYS

    def close(self) -> None:
        cv2.destroyAllWindows()
