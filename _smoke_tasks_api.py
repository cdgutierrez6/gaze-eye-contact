"""Smoke test de la MediaPipe Tasks API (FaceLandmarker) en mediapipe 0.10.35.

Objetivo: confirmar la forma EXACTA de la API (construccion, detect, salida)
antes de integrar el pipeline, ya que la API legacy `solutions.face_mesh` fue
removida en esta version. No requiere webcam: usa una imagen sintetica.
"""
import os

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "face_landmarker.task")

# Construccion en modo IMAGE (para smoke test; el pipeline real usa VIDEO).
base = mp_python.BaseOptions(model_asset_path=MODEL)
options = vision.FaceLandmarkerOptions(
    base_options=base,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
detector = vision.FaceLandmarker.create_from_options(options)
print("FaceLandmarker construido OK")

# Imagen sintetica (sin cara -> 0 detecciones, pero valida que detect() corre).
frame = np.zeros((480, 640, 3), dtype=np.uint8)
mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
result = detector.detect(mp_image)
print("detect() corrio OK. Caras detectadas:", len(result.face_landmarks))
print("RunningModes disponibles:", [m for m in dir(vision.RunningMode) if not m.startswith("_")])
detector.close()
print("SMOKE TEST OK")
