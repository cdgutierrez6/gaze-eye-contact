# Eye-Contact Webcam · Corrección de contacto visual local

Real-time, **100% on-device** eye-contact correction. It detects your eyes with MediaPipe
FaceLandmarker, geometrically warps *only the two eye patches* toward the camera, and streams
the result to a preview window or to **OBS Virtual Camera** for Zoom / Meet / Teams. No cloud,
no CUDA, no NPU — designed for an Intel UHD iGPU on a plain USB webcam.

Corrección de contacto visual en **tiempo real y 100% local**. Detecta tus ojos con MediaPipe
FaceLandmarker, deforma geométricamente *solo los dos parches oculares* hacia la cámara, y envía
el resultado a una ventana de vista previa o a **OBS Virtual Camera** para Zoom / Meet / Teams.
Sin nube, sin CUDA, sin NPU — pensado para una iGPU Intel UHD y una webcam USB común.

---

<details open>
<summary>🇺🇸 English</summary>

## How it works

The heavy per-pixel work is bounded to the two eye ROIs (~60×40 px each), never the full
frame. Detection uses the MediaPipe **Tasks API** (`FaceLandmarker`) with the
`models/face_landmarker.task` bundle, which emits the 478-point refined mesh (iris included).
Two invariants keep it from looking uncanny and are enforced by tests, not comments:

- **No tremble** — an EMA smooths the landmarks *and* the applied warp vector, and the
  compositor rounds to nearest so "warp off" is a byte-for-byte no-op (no per-frame shimmer).
- **Fade-out** — inside a ~15° head cone the correction is full; from 15° to ~27° it fades
  linearly to zero; beyond that it is off. Turning the head far *disables* the warp instead
  of distorting the eyes. The fade multiplies the displacement geometry (not the blend
  alpha), so the eye slides back to its true position with no double-pupil ghost.

## Requirements

- Windows 11, **Python 3.11+** (verified end-to-end on 3.12.10)
- A USB webcam (UVC)
- `models/face_landmarker.task` (the MediaPipe face-landmarker bundle; already included here)
- For the virtual camera: **OBS Studio** (see below)

## Setup

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> `mediapipe` pulls in `opencv-contrib-python` automatically. Keep it — do **not** uninstall
> it, and keep it at the same version as `opencv-python`. Both import cleanly as `cv2`.

## Get the model (if `models/face_landmarker.task` is missing)

Download the official **face_landmarker.task** bundle from Google's MediaPipe model page and
save it to `models/face_landmarker.task`. It contains the refined mesh with iris points that
the gaze estimate needs.

## Install OBS (for the virtual camera)

1. Download and install **OBS Studio** from the official site (`obsproject.com`).
2. Launch OBS once and click **Start Virtual Camera** (this registers the DirectShow
   backend that `pyvirtualcam` targets), then close OBS.
3. From then on `--virtualcam` works without OBS running.

## Run

Preview (verify the effect and read the FPS overlay — no OBS needed):

```powershell
python main.py --preview --width 1280 --height 720
```

Virtual camera (then pick **"OBS Virtual Camera"** in Zoom/Meet/Teams):

```powershell
python main.py --virtualcam
```

All options:

```powershell
python main.py --camera-index 0 --width 1280 --height 720 --gaze-strength 0.6 --preview
```

| Flag | Meaning | Default |
|------|---------|---------|
| `--camera-index` | Webcam index | `0` |
| `--width` / `--height` | Capture resolution | `1280` / `720` |
| `--gaze-strength` | Correction intensity (raise for a stronger shift) | `0.5` |
| `--preview` | Side-by-side original vs corrected + FPS | on |
| `--virtualcam` | Stream corrected feed to OBS Virtual Camera | off |

Quit: **ESC** or **q** in preview; **Ctrl+C** in virtual-camera mode.

## Tests

```powershell
pytest
```

The suite proves the fade-out and EMA invariants, the displacement feather, the compositor
identity (byte-for-byte no-op when the warp is off), and that a degenerate head-pose solve
fades out instead of crashing. It is pure NumPy/OpenCV — it needs neither a camera nor a live
MediaPipe graph, so it runs anywhere.

## Privacy

The webcam feed never leaves the process: there are no network, socket, or HTTP imports
anywhere in the code. All processing is local.

</details>

<details>
<summary>🇨🇴 Español</summary>

## Cómo funciona

El trabajo pesado por píxel se limita a las dos regiones de los ojos (~60×40 px cada una),
nunca al frame completo. La detección usa la **Tasks API** de MediaPipe (`FaceLandmarker`) con
el bundle `models/face_landmarker.task`, que entrega la malla refinada de 478 puntos (iris
incluido). Dos invariantes evitan el efecto "uncanny" y se garantizan con tests, no con
comentarios:

- **No temblar** — una EMA suaviza los landmarks *y* el vector de warp aplicado, y el
  compositor redondea al entero más cercano para que "warp apagado" sea un no-op byte a byte
  (sin shimmer por frame).
- **Fade-out** — dentro de un cono de cabeza de ~15° la corrección es plena; de 15° a ~27°
  decae linealmente a cero; más allá se apaga. Girar mucho la cabeza *desactiva* el warp en
  vez de deformar los ojos. El fade multiplica la geometría del desplazamiento (no el alpha
  del blend), así el ojo vuelve suave a su posición real sin fantasma de doble pupila.

## Requisitos

- Windows 11, **Python 3.11+** (verificado end-to-end en 3.12.10)
- Webcam USB (UVC)
- `models/face_landmarker.task` (bundle de MediaPipe; ya incluido aquí)
- Para la cámara virtual: **OBS Studio** (ver abajo)

## Instalación

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> `mediapipe` instala `opencv-contrib-python` automáticamente. Consérvalo — **no** lo
> desinstales, y mantenlo en la misma versión que `opencv-python`. Ambos importan como `cv2`.

## Conseguir el modelo (si falta `models/face_landmarker.task`)

Descarga el bundle oficial **face_landmarker.task** desde la página de modelos de MediaPipe y
guárdalo en `models/face_landmarker.task`. Contiene la malla refinada con los puntos del iris
que necesita la estimación de mirada.

## Instalar OBS (para la cámara virtual)

1. Descarga e instala **OBS Studio** desde el sitio oficial (`obsproject.com`).
2. Abre OBS una vez y pulsa **Iniciar cámara virtual** (esto registra el backend DirectShow
   que usa `pyvirtualcam`), luego cierra OBS.
3. Desde ahí, `--virtualcam` funciona sin OBS abierto.

## Uso

Vista previa (verifica el efecto y lee el FPS — sin OBS):

```powershell
python main.py --preview --width 1280 --height 720
```

Cámara virtual (luego elige **"OBS Virtual Camera"** en Zoom/Meet/Teams):

```powershell
python main.py --virtualcam
```

Todas las opciones:

```powershell
python main.py --camera-index 0 --width 1280 --height 720 --gaze-strength 0.6 --preview
```

Salir: **ESC** o **q** en vista previa; **Ctrl+C** en modo cámara virtual.

## Tests

```powershell
pytest
```

Prueban los invariantes de fade-out y EMA, el feather del desplazamiento, la identidad del
compositor (no-op byte a byte con el warp apagado) y que un pose-solve degenerado hace
fade-out en vez de reventar. Son NumPy/OpenCV puro: no necesitan cámara ni grafo MediaPipe
vivo, corren en cualquier lado.

## Privacidad

El feed de la webcam nunca sale del proceso: no hay imports de red, sockets ni HTTP en el
código. Todo el procesamiento es local.

</details>

---

## Support & License / Apoyo y Licencia

If this 100% local, zero-cloud eye-contact tool helps you in meetings or interviews, consider starring the repo or sponsoring future cross-platform improvements:

- **GitHub Sponsors:** [Sponsor `@cdgutierrez6`](https://github.com/sponsors/cdgutierrez6)
- **License:** MIT — see [LICENSE](LICENSE).
