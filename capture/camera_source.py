"""Webcam adapter around cv2.VideoCapture with fail-fast open and recoverable reads."""

from __future__ import annotations

import sys
from typing import Optional, Tuple

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Camera could not be opened/configured — unrecoverable, so the app aborts."""


class CameraReadError(RuntimeError):
    """A single frame read failed — recoverable, so the runner skips the frame."""


def _default_backend() -> int:
    # DirectShow is the reliable UVC backend on Windows; elsewhere let OpenCV choose.
    return cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


class CameraSource:
    """Fail-fast on open (a busy/absent camera aborts with a clear message instead of an
    infinite silent loop). Per-frame read failures are raised as a distinct, recoverable
    type so the caller can decide between "skip one frame" and "the device is gone"."""

    def __init__(self, index: int, width: int, height: int, fps: int,
                 backend: Optional[int] = None) -> None:
        self._index = index
        self._width = width
        self._height = height
        self._fps = fps
        self._backend = backend if backend is not None else _default_backend()
        self._capture: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        capture = cv2.VideoCapture(self._index, self._backend)
        if not capture.isOpened():
            raise CameraError(
                f"Cannot open camera index {self._index}. It may be busy (another app is "
                f"using it), disconnected, or the index may be wrong. Try --camera-index 1."
            )
        # MJPG lets a USB2.0 UVC camera deliver 720p at a usable frame rate: raw YUY2 720p
        # exceeds USB2.0 bandwidth and drops to ~10 fps. ORDER MATTERS on Windows/DirectShow:
        # several UVC drivers RESET the pixel format back to YUY2 when the resolution changes,
        # so MJPG must be (re)applied AFTER width/height or it silently reverts. Verified on
        # this hardware: applying MJPG before the resolution => 10 fps; after => 29.6 fps.
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        capture.set(cv2.CAP_PROP_FPS, self._fps)
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        ok, _ = capture.read()  # warm-up read verifies the pipeline actually delivers frames
        if not ok:
            capture.release()
            raise CameraError(
                f"Camera index {self._index} opened but returned no frame. Close other apps "
                f"using the webcam and retry."
            )
        self._capture = capture

    @property
    def actual_size(self) -> Tuple[int, int]:
        if self._capture is None:
            raise CameraError("Camera not opened.")
        w = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or self._width
        h = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self._height
        return w, h

    def read(self) -> np.ndarray:
        if self._capture is None:
            raise CameraError("Camera not opened. Call open() first.")
        try:
            ok, frame = self._capture.read()
        except cv2.error as exc:  # OpenCV surfaces device hiccups as cv2.error
            raise CameraReadError(f"Frame read failed: {exc}") from exc
        if not ok or frame is None:
            raise CameraReadError("Camera returned an empty frame.")
        return frame

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "CameraSource":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
