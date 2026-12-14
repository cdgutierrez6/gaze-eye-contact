"""Single source of truth for every tunable in the pipeline.

All magic numbers live here (or arrive via CLI). Any other module that needs a
threshold, gain, alpha or cone angle reads it from a Config instance — never a
literal. Config is a frozen dataclass so a running pipeline cannot mutate its
own knobs mid-stream, and it validates itself on construction (fail-fast).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

# Resolved from THIS file's location (not the cwd) so the default works no matter where the
# app is launched from. Existence is checked in FaceMeshDetector (fail-fast at point of use),
# NOT here — keeping Config free of I/O lets the pure-NumPy tests build a Config anywhere.
_DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "face_landmarker.task"
)


@dataclass(frozen=True)
class Config:
    # --- Capture / CLI-driven ---
    camera_index: int = 0
    width: int = 1280
    height: int = 720
    gaze_strength: float = 0.5
    mode: str = "preview"                 # "preview" | "virtualcam"
    camera_backend: Optional[int] = None  # None => resolved per-platform in CameraSource
    capture_fps: int = 30

    # --- FaceMesh / FaceLandmarker detector ---
    face_landmarker_model_path: str = _DEFAULT_MODEL_PATH
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5   # Tasks-API face-presence gate (VIDEO mode)
    min_tracking_confidence: float = 0.5

    # --- Eye ROI ---
    # Margin added around the eye contour, as a fraction of eye width. The ROI is derived
    # from the eye's own scale so it tracks the face moving nearer/farther (never a fixed box).
    roi_margin_fraction: float = 0.4

    # --- Gaze estimation ---
    # Where a "looking-at-camera" iris sits, as an offset from the eye center in eye-width
    # units. The camera is above the screen, so the target is slightly ABOVE center
    # (negative y = up). Correcting mostly vertically is the "dominante vertical" intent.
    target_offset_x_norm: float = 0.0
    target_offset_y_norm: float = -0.06
    vertical_gain: float = 1.0
    horizontal_gain: float = 0.4
    # Cap on correction magnitude, as a fraction of eye width. Prevents the uncanny look of
    # an over-large offset (the fade-out handles head turns; this handles per-eye magnitude).
    max_displacement_fraction: float = 0.18

    # --- Temporal smoothing (EMA) ---
    ema_alpha_landmarks: float = 0.5   # seam 1: de-jitter the raw landmarks
    ema_alpha_gaze: float = 0.35       # seam 2: smooth the applied (already gated) vector

    # --- Gaze gate (Maxine-style fade-out) ---
    gaze_cone_full_deg: float = 15.0    # full correction within this head angle
    gaze_cone_cutoff_deg: float = 27.0  # correction fully OFF at/after this angle
    active_eps_px: float = 0.4          # |smoothed vector| below this => CPU short-circuit

    # --- Warp / compositor ---
    feather_sigma_fraction: float = 0.22    # displacement gaussian sigma, fraction of eye width
    mask_half_width_fraction: float = 0.5   # elliptical mask semi-axis x, fraction of ROI width
    mask_half_height_fraction: float = 0.55  # elliptical mask semi-axis y, fraction of ROI height
    mask_feather: float = 0.6               # softness of the elliptical mask edge

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"width/height must be positive, got {self.width}x{self.height}")
        if self.camera_index < 0:
            raise ValueError(f"camera-index must be >= 0, got {self.camera_index}")
        if self.gaze_strength < 0:
            raise ValueError(f"gaze-strength must be >= 0, got {self.gaze_strength}")
        if self.mode not in ("preview", "virtualcam"):
            raise ValueError(f"mode must be 'preview' or 'virtualcam', got {self.mode!r}")
        if not 0.0 < self.ema_alpha_landmarks <= 1.0:
            raise ValueError(f"ema_alpha_landmarks must be in (0, 1], got {self.ema_alpha_landmarks}")
        if not 0.0 < self.ema_alpha_gaze <= 1.0:
            raise ValueError(f"ema_alpha_gaze must be in (0, 1], got {self.ema_alpha_gaze}")
        if self.gaze_cone_cutoff_deg <= self.gaze_cone_full_deg:
            raise ValueError("gaze_cone_cutoff_deg must be greater than gaze_cone_full_deg")


def config_from_args(args) -> Config:
    """Map a parsed argparse Namespace onto an immutable Config.

    The CLI is the only override surface; everything else keeps its named default.
    """
    mode = "virtualcam" if getattr(args, "virtualcam", False) else "preview"
    return Config(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        gaze_strength=args.gaze_strength,
        mode=mode,
    )
