"""Interface layer: the capture loop that ties camera -> processor -> sink together."""

from __future__ import annotations

import logging
import time

from capture.camera_source import CameraReadError, CameraSource
from output.frame_sink import FrameSink
from pipeline.frame_processor import FrameProcessor

logger = logging.getLogger("eye_contact.runner")

_FPS_REPORT_INTERVAL_S = 1.0
_MAX_CONSECUTIVE_READ_ERRORS = 30  # ~1s of pure failures at 30fps => treat the device as gone


class Runner:
    """Pulls frames, runs the processor, dispatches to the sink, measures FPS once per
    second, and degrades gracefully: a bad frame is skipped; a processing error passes the
    original through. Never crashes the live stream. Clean shutdown on ESC/q or Ctrl+C."""

    def __init__(self, camera: CameraSource, processor: FrameProcessor, sink: FrameSink) -> None:
        self._camera = camera
        self._processor = processor
        self._sink = sink

    def run(self) -> None:
        window_start = time.perf_counter()
        frames_in_window = 0
        current_fps = 0.0
        consecutive_read_errors = 0

        try:
            while True:
                try:
                    frame = self._camera.read()
                    consecutive_read_errors = 0
                except CameraReadError as exc:
                    consecutive_read_errors += 1
                    logger.warning("Skipped frame (%s). Consecutive errors: %d",
                                   exc, consecutive_read_errors)
                    if consecutive_read_errors >= _MAX_CONSECUTIVE_READ_ERRORS:
                        logger.error("Too many consecutive read failures; stopping.")
                        break
                    continue

                try:
                    corrected = self._processor.process(frame)
                except Exception:
                    # A warp bug must degrade to passthrough, never kill the live stream.
                    logger.exception("Frame processing failed; passing the original through.")
                    corrected = frame

                if not self._sink.send(frame, corrected, current_fps):
                    break

                frames_in_window += 1
                elapsed = time.perf_counter() - window_start
                if elapsed >= _FPS_REPORT_INTERVAL_S:
                    current_fps = frames_in_window / elapsed
                    logger.info("FPS: %.1f", current_fps)
                    window_start = time.perf_counter()
                    frames_in_window = 0
        except KeyboardInterrupt:
            logger.info("Interrupted by user (Ctrl+C).")
        finally:
            self._sink.close()
