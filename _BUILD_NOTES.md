# Build notes (del pipeline)

## run_instructions

VENV YA EXISTENTE (verificado: Python 3.12.10, mediapipe 0.10.35, opencv 5.0.0.93, numpy 2.5.1, pyvirtualcam 0.15.0, pytest 9.1.1). Desde C:\Users\ASUS\Documents\claude projects\gaze-eye-contact en PowerShell:

# 1) Activar el venv existente
.\venv\Scripts\Activate.ps1

# 2) (Solo si recreas el entorno) instalar deps
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3) Correr los tests (18 pasan; NumPy/OpenCV puro, sin camara ni MediaPipe vivo)
pytest -q

# 4) Modo PREVIEW (verificar el efecto y leer FPS, sin OBS). ESC o q para salir.
python main.py --preview --width 1280 --height 720

# 5) Modo camara virtual (requiere OBS instalado + "Iniciar camara virtual" una vez).
python main.py --virtualcam

# Todas las opciones:
python main.py --camera-index 0 --width 1280 --height 720 --gaze-strength 0.6 --preview

# Sin activar el venv, invoca el interprete directo:
.\venv\Scripts\python.exe -m pytest -q
.\venv\Scripts\python.exe main.py --preview

NOTA: models\face_landmarker.task (3.75 MB) ya esta presente y es obligatorio; la ruta por defecto se resuelve desde config.py, funciona desde cualquier cwd.

## notas

QUE SE VERIFICO CORRIENDO (no solo "compila"):
- Entorno REAL del venv del proyecto: Python 3.12.10, mediapipe 0.10.35, opencv-python 5.0.0.93 (+ opencv-contrib-python 5.0.0.93, dependencia de mediapipe), numpy 2.5.1, pyvirtualcam 0.15.0, pytest 9.1.1. requirements.txt ahora == este entorno.
- Auditoria de TODOS los simbolos cv2 que usa el codigo contra cv2 5.0: todos presentes (VideoWriter_fourcc, CAP_DSHOW, solvePnP, SOLVEPNP_ITERATIVE, Rodrigues, remap, etc.). Ninguna llamada rota por el salto 4.x->5.0.
- pytest: 18/18 pasan (incluye los 2 tests nuevos).
- Integracion end-to-end sin webcam: (A) FaceMeshDetector real construye y corre en RunningMode.VIDEO con timestamps estrictamente crecientes; frame en negro -> None (passthrough). (B) cadena completa vision->warp->composite con detector stub de cara sintetica -> modifica 13.647 px localizados en los ojos (1.5% del frame, bajo el limite de 2%), probando que el warp se aplica y queda acotado a los parches.
- Reproduccion del bug #2 confirmada y corregida: con datos de "warp apagado", el cast truncante cambiaba 110 px (el juez reporto 112/7200); np.rint cambia 0.
- Confirmado empiricamente que landmarks no-finitos hacen que cv2.solvePnP LANCE cv2.error (no devuelve solved=False) en OpenCV 5.0 -> justifica el try/except del fix #3; hay un test-guardia que falla si un OpenCV futuro deja de lanzar.

MUST-FIX APLICADOS:
1. face_mesh_detector.py migrado de mp.solutions.face_mesh (removida) a la Tasks API (vision.FaceLandmarker, RunningMode.VIDEO, num_faces=1, models/face_landmarker.task). Se mantuvo IDENTICO el contrato publico detect(frame_bgr)->(478,2)|None, asi que FrameProcessor/main NO cambian de logica. Timestamps monotonos sintetizados del reloj (VIDEO los exige crecientes). Fail-fast con FaceMeshDetectorError si falta el modelo (capturado en main). requirements.txt fijado al env verificado.
2. compositor.py: np.clip(np.rint(blended),0,255).astype(uint8). Comentario/docstring corregidos: el redondeo-al-cercano es lo que hace valer la identidad byte-a-byte (antes el comentario "mentia" segun el cast real). Nuevo tests/test_compositor.py (identidad byte-a-byte + mascara plena en iris que decae al borde).
3. gaze_estimator.head_angle_deg: cv2.solvePnP envuelto en try/except cv2.error -> devuelve gaze_cone_cutoff_deg (se conserva tambien el if not solved). Nuevo tests/test_gaze_estimator.py (degenerado devuelve cutoff sin lanzar + happy-path frontal ~0 deg + guardia de que el input sigue lanzando).

DECISIONES DE DISENO (REGLA #9, mantenibilidad):
- Radio de impacto minimo: se conservo el nombre de clase FaceMeshDetector y su interfaz, de modo que toda la tuberia downstream sigue intacta (preferir ANADIR sobre reescribir; ningun core borrado).
- Config sin I/O: la ruta del modelo se resuelve desde __file__ pero su existencia se valida en el detector (punto de uso), no en Config.__post_init__, para que los tests puros de NumPy sigan construyendo Config en cualquier maquina sin el modelo.
- Consistencia del anti-patron de "traceback por frame": ademas del fix #3, se blindo el detector para el caso de un bundle sin iris (<478 landmarks) -> desactiva correccion (return None) y avisa UNA sola vez, en vez de dejar que el indice del iris lance IndexError por frame. Es aditivo y no toca el happy path (478>=478).

LIMITACIONES HONESTAS:
- No pude hacer la verificacion VISUAL final con la webcam real de Cristian (soy subagente sin camara). Verifique: carga del modelo, inferencia en VIDEO, monotonia de timestamps, y TODA la cadena de warp corriendo sobre este cv2/numpy con una cara sintetica inyectada. Falta el ultimo paso humano: abrir `python main.py --preview`, mirar la camara y confirmar que (a) la correccion de mirada se ve natural, (b) el FPS >= 24 @ 720p en el i7-13620H/UHD, y (c) el fade-out al girar la cabeza. El objetivo de rendimiento no se pudo medir headless.
- El conteo de 478 landmarks con cara real esta garantizado por ESTE bundle face_landmarker.task (3.75 MB, el oficial refinado con iris) pero no lo ejercite con una deteccion real de cara; el guard del detector cubre el caso contrario sin crashear.
- Los timestamps VIDEO se derivan del reloj de pared; si el sistema se congela, el max(prev+1) garantiza monotonia pero el tracker podria ver un salto temporal (efecto benigno: a lo sumo re-deteccion).

OPORTUNIDADES DE MEJORA:
1. Anadir un modo de captura desde archivo/video (o un pequeno set de imagenes de cara con licencia) para un test de integracion que SI ejercite MediaPipe detectando una cara real y afirme len==478 e iris presente — cerraria el unico hueco de verificacion que queda.
2. Medir FPS real y, si <24 @ 720p, considerar bajar resolucion de deteccion (correr FaceLandmarker sobre un frame reducido y escalar landmarks) — hoy detecta a resolucion completa.
3. Evaluar RunningMode.LIVE_STREAM (callback asincrono) si la latencia de detect_for_video sincrono limita el FPS; implicaria reestructurar el Runner, por eso NO se hizo ahora (seria cambio de arquitectura, no un must-fix).
