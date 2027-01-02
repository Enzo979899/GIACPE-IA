"""Adaptador heredado para Roboflow Inference Server.

Procesa un vídeo recibido como entrada y devuelve el resumen en memoria. No
genera MP4 anotado ni JSON local: Spring recibe las evidencias seleccionadas y
es quien las conserva.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
from giacpe_ai.video_timing import frame_seconds

MODELO = os.getenv("ROBOFLOW_MODEL_ID", "weapons-detection-t9v67/1")
SERVIDOR = os.getenv("ROBOFLOW_INFERENCE_URL", "http://roboflow:9001/infer/object_detection")
UMBRAL_CONFIANZA = float(os.getenv("ROBOFLOW_CONFIDENCE", "0.50"))
MOSTRAR_PROGRESO_CADA = 50


def detectar(frame, numero: int) -> dict:
    correcto, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not correcto:
        raise RuntimeError(f"No se pudo codificar el fotograma {numero}")
    payload = {
        "id": f"guardian-video-frame-{numero}",
        "model_id": MODELO,
        "image": {"type": "base64", "value": base64.b64encode(jpg.tobytes()).decode("ascii")},
        "confidence": UMBRAL_CONFIANZA,
        "disable_active_learning": True,
        "disable_model_monitoring": True,
    }
    request = Request(
        SERVIDOR, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urlopen(request, timeout=90) as response:
            result = json.load(response)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Roboflow HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise RuntimeError(f"No se puede conectar con Roboflow: {error}") from error
    if not isinstance(result, dict) or not isinstance(result.get("predictions"), list):
        raise RuntimeError(f"Respuesta inesperada de Roboflow: {str(result)[:300]}")
    return result


def analizar_video(video_path: Path, frame_callback=None) -> dict:
    """Procesa todos los fotogramas y devuelve un resultado que el worker enviará a Spring."""

    if not video_path.is_file():
        raise FileNotFoundError(f"No existe el vídeo: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV no puede abrir {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0 or fps > 240:
        fps = 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    estimated = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("No se ha podido leer la resolución del vídeo")

    records = []
    class_counts = Counter()
    frames_with_detection = 0
    frame_number = 0
    times = frame_seconds(video_path, fps)
    error = None
    started = time.perf_counter()
    try:
        while True:
            read, frame = capture.read()
            if not read:
                break
            frame_number += 1
            predictions = detectar(frame, frame_number)["predictions"]
            if predictions:
                frames_with_detection += 1
                class_counts.update(str(item.get("class", "unknown")) for item in predictions)
            record = {
                "frame": frame_number,
                "second": next(times, (frame_number - 1) / fps),
                "predictions": predictions,
            }
            if frame_callback is None:
                records.append(record)
            else:
                frame_callback(record)
            if frame_number % MOSTRAR_PROGRESO_CADA == 0:
                print(
                    f"Fotogramas: {frame_number}/{estimated or '?'} | con detecciones: {frames_with_detection}",
                    file=sys.stderr, flush=True
                )
    except KeyboardInterrupt:
        error = "Interrumpido por el usuario"
    except Exception as exc:
        error = str(exc)
    finally:
        times.close()
        capture.release()

    complete = error is None and (estimated == 0 or frame_number == estimated)
    return {
        "modelId": MODELO,
        "server": "Roboflow Inference local",
        "confidenceThreshold": UMBRAL_CONFIANZA,
        "fps": fps,
        "resolution": {"width": width, "height": height},
        "framesEstimated": estimated,
        "framesProcessed": frame_number,
        "framesWithDetections": frames_with_detection,
        "detectionsByClass": dict(class_counts),
        "processingSeconds": round(time.perf_counter() - started, 2),
        "complete": complete,
        "error": error,
        "frames": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Análisis Roboflow sin persistencia local")
    parser.add_argument("--video", type=Path, required=True, help="Vídeo descargado temporalmente por el worker")
    args = parser.parse_args()
    print(json.dumps(analizar_video(args.video), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
