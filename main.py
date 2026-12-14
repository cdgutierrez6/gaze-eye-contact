"""Composition root: parse the CLI, build Config, wire the concrete adapters, run the loop.

Run:
    python main.py --preview
    python main.py --virtualcam
    python main.py --camera-index 0 --width 1280 --height 720 --gaze-strength 0.6
"""

from __future__ import annotations

import argparse
import logging
import sys

from config import Config, config_from_args


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eye-contact-webcam",
        description="Local, real-time eye-contact correction for your webcam "
                    "(geometric iris warp; 100% on-device, no cloud).",
    )
    defaults = Config()
    parser.add_argument("--camera-index", type=int, default=defaults.camera_index,
                        help="Webcam index (default: %(default)s).")
    parser.add_argument("--width", type=int, default=defaults.width,
                        help="Capture width (default: %(default)s).")
    parser.add_argument("--height", type=int, default=defaults.height,
                        help="Capture height (default: %(default)s).")
    parser.add_argument("--gaze-strength", type=float, default=defaults.gaze_strength,
                        help="Correction intensity, 0..1+ (default: %(default)s).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true",
                      help="Show original vs corrected side by side (default).")
    mode.add_argument("--virtualcam", action="store_true",
                      help="Stream the corrected feed to 'OBS Virtual Camera'.")
    return parser


def _build_sink(config: Config, width: int, height: int, log: logging.Logger):
    """Return the FrameSink for the requested mode, or None if it cannot be created."""
    if config.mode == "virtualcam":
        from output.virtual_camera_sink import VirtualCameraError, VirtualCameraSink
        try:
            return VirtualCameraSink(width, height, config.capture_fps)
        except VirtualCameraError as exc:
            log.error("%s", exc)
            return None
    from output.preview_sink import PreviewSink
    return PreviewSink()


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("eye_contact.main")

    args = _build_parser().parse_args(argv)
    try:
        config = config_from_args(args)
    except ValueError as exc:
        log.error("Invalid configuration: %s", exc)
        return 2

    # Heavy/native imports happen here so --help and config errors never require
    # mediapipe/opencv to be importable.
    try:
        from capture.camera_source import CameraError, CameraSource
        from pipeline.frame_processor import FrameProcessor
        from pipeline.runner import Runner
        from vision.face_mesh_detector import FaceMeshDetector, FaceMeshDetectorError
    except ImportError as exc:
        log.error("A required dependency is missing (%s). Run: pip install -r requirements.txt", exc)
        return 1

    try:
        with CameraSource(config.camera_index, config.width, config.height,
                          config.capture_fps, config.camera_backend) as camera:
            actual_w, actual_h = camera.actual_size
            if (actual_w, actual_h) != (config.width, config.height):
                log.info("Camera delivered %dx%d (requested %dx%d).",
                         actual_w, actual_h, config.width, config.height)

            sink = _build_sink(config, actual_w, actual_h, log)
            if sink is None:
                return 1

            with FaceMeshDetector(config) as detector:
                processor = FrameProcessor(config, detector)
                log.info("Running in %s mode. Press ESC/q (preview) or Ctrl+C to stop.",
                         config.mode)
                Runner(camera, processor, sink).run()
    except (CameraError, FaceMeshDetectorError) as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
