"""Streams the corrected frame to 'OBS Virtual Camera', selectable in Zoom/Meet/Teams."""

from __future__ import annotations

import cv2
import numpy as np

from output.frame_sink import FrameSink


class VirtualCameraError(RuntimeError):
    """The virtual camera backend is unavailable (e.g. OBS Virtual Camera not installed)."""


class VirtualCameraSink(FrameSink):
    """Publishes frames through pyvirtualcam. The camera is created in RGB and each BGR
    frame is converted once, which is robust across pyvirtualcam versions and cheap next
    to face detection."""

    def __init__(self, width: int, height: int, fps: int) -> None:
        try:
            import pyvirtualcam
        except ImportError as exc:
            raise VirtualCameraError(
                "pyvirtualcam is not installed. Run: pip install -r requirements.txt"
            ) from exc

        try:
            self._camera = pyvirtualcam.Camera(
                width=width, height=height, fps=fps, fmt=pyvirtualcam.PixelFormat.RGB
            )
        except Exception as exc:  # backend registration/availability errors surface here
            raise VirtualCameraError(
                "Could not start the virtual camera. Install OBS Studio (which bundles the "
                "'OBS Virtual Camera' backend) and launch it once so the backend is "
                f"registered, then retry. Original error: {exc}"
            ) from exc

    def send(self, original: np.ndarray, corrected: np.ndarray, fps: float) -> bool:
        rgb = cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB)
        self._camera.send(rgb)
        self._camera.sleep_until_next_frame()
        return True

    def close(self) -> None:
        camera = getattr(self, "_camera", None)
        if camera is not None:
            camera.close()
