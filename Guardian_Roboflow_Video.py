"""Guardian IA: analiza un vídeo completo con Roboflow Inference LOCAL.

Requisitos: Python con opencv-python instalado y el servicio Roboflow accesible
mediante ROBOFLOW_INFERENCE_URL. En Docker Compose se usa por defecto
http://roboflow:9001/infer/object_detection.

Guarda un MP4 anotado y un JSON de resultados. No requiere API key para
analizar mientras el modelo permanezca cargado en el servidor local.
"""

import base64
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2


# --- CONFIGURACIÓN: solo cambiar estas líneas si cambias de vídeo/modelo ---
BASE = Path(os.getenv("GIACPE_BASE", Path(__file__).resolve().parent))
VIDEO_ORIGINAL = Path(os.getenv("GIACPE_VIDEO", str(BASE / "videos" / "Discusion_normal_01.mp4")))
RESULTADOS_BASE = Path(os.getenv("GIACPE_RESULTS", str(BASE / "results" / "Roboflow" / "Weapons_Detection")))
MODELO = os.getenv("ROBOFLOW_MODEL_ID", "weapons-detection-t9v67/1")
SERVIDOR = os.getenv("ROBOFLOW_INFERENCE_URL", "http://roboflow:9001/infer/object_detection")
UMBRAL_CONFIANZA = float(os.getenv("ROBOFLOW_CONFIDENCE", "0.50"))
MOSTRAR_PROGRESO_CADA = 50  # fotogramas
# -------------------------------------------------------------------------


def detectar(frame, numero):
    """Envía UN fotograma al servidor local, sin usar la API cloud."""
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
    req = Request(
        SERVIDOR,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(req, timeout=90) as respuesta:
            resultado = json.load(respuesta)
    except HTTPError as error:
        detalle = error.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Roboflow HTTP {error.code}: {detalle}") from error
    except URLError as error:
        raise RuntimeError(
            "No se puede conectar con Roboflow local. "
            "Comprueba 'docker ps --filter name=guardian-roboflow'. "
            f"Detalle: {error}"
        ) from error

    if not isinstance(resultado, dict) or not isinstance(resultado.get("predictions"), list):
        raise RuntimeError(f"Respuesta inesperada de Roboflow: {str(resultado)[:300]}")
    return resultado


def dibujar_detecciones(frame, predicciones):
    alto, ancho = frame.shape[:2]
    for pred in predicciones:
        x = float(pred["x"])
        y = float(pred["y"])
        w = float(pred["width"])
        h = float(pred["height"])
        clase = str(pred.get("class", "objeto"))
        confianza = float(pred.get("confidence", 0))

        izquierda = max(0, min(ancho - 1, round(x - w / 2)))
        arriba = max(0, min(alto - 1, round(y - h / 2)))
        derecha = max(0, min(ancho - 1, round(x + w / 2)))
        abajo = max(0, min(alto - 1, round(y + h / 2)))
        color = (0, 255, 0)  # verde BGR

        cv2.rectangle(frame, (izquierda, arriba), (derecha, abajo), color, 2)
        etiqueta = f"{clase} {confianza:.1%}"
        escala = max(0.5, min(0.8, ancho / 1500))
        (txt_w, txt_h), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, escala, 2)
        fondo_y = max(txt_h + 6, arriba - 5)
        cv2.rectangle(frame, (izquierda, fondo_y - txt_h - 6),
                      (min(ancho - 1, izquierda + txt_w + 8), fondo_y + 3), (20, 20, 20), -1)
        cv2.putText(frame, etiqueta, (izquierda + 3, fondo_y - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, escala, color, 2, cv2.LINE_AA)
    return frame


def main():
    if not VIDEO_ORIGINAL.is_file():
        print(f"ERROR: No encuentro el vídeo:\n{VIDEO_ORIGINAL}")
        print("Modifica VIDEO_ORIGINAL al inicio de este archivo.")
        return

    carpeta_videos = RESULTADOS_BASE / "videos"
    carpeta_json = RESULTADOS_BASE / "resultados"
    carpeta_videos.mkdir(parents=True, exist_ok=True)
    carpeta_json.mkdir(parents=True, exist_ok=True)

    sello = datetime.now().strftime("%Y%m%d_%H%M%S")
    nombre = f"{VIDEO_ORIGINAL.stem}_{sello}"
    salida_video = carpeta_videos / f"{nombre}_detectado.mp4"
    salida_json = carpeta_json / f"{nombre}.json"

    captura = cv2.VideoCapture(str(VIDEO_ORIGINAL))
    if not captura.isOpened():
        print(f"ERROR: OpenCV no puede abrir {VIDEO_ORIGINAL}")
        return

    fps = float(captura.get(cv2.CAP_PROP_FPS))
    if fps <= 0 or fps > 240:
        fps = 30.0
        print("AVISO: FPS no detectados; se usará 30 para la salida y las marcas de tiempo.")
    ancho = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_estimado = int(captura.get(cv2.CAP_PROP_FRAME_COUNT))
    if ancho <= 0 or alto <= 0:
        captura.release()
        print("ERROR: No se ha podido leer la resolución del vídeo.")
        return

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    escritor = cv2.VideoWriter(str(salida_video), fourcc, fps, (ancho, alto))
    if not escritor.isOpened():
        captura.release()
        print("ERROR: No se puede crear el MP4 de salida. Comprueba disco o códecs.")
        return

    registros = []
    conteo_clases = Counter()
    fotogramas_con_deteccion = 0
    numero = 0
    error_final = None
    comienzo = time.perf_counter()

    print("\n=== GUARDIAN: ROBOFLOW VÍDEO COMPLETO (LOCAL) ===")
    print(f"Entrada: {VIDEO_ORIGINAL}")
    print(f"Modelo: {MODELO} | confianza mínima: {UMBRAL_CONFIANZA:.0%}")
    print(f"Fotogramas: {total_estimado or 'desconocido'} | FPS originales: {fps:.2f}")
    print("Procesando TODOS los fotogramas, sin saltos...\n")

    try:
        while True:
            leido, frame = captura.read()
            if not leido:
                break
            numero += 1
            respuesta = detectar(frame, numero)
            predicciones = respuesta["predictions"]

            if predicciones:
                fotogramas_con_deteccion += 1
                conteo_clases.update(str(p.get("class", "desconocida")) for p in predicciones)

            registros.append({
                "fotograma": numero,
                "segundo": round((numero - 1) / fps, 3),
                "predictions": predicciones,
            })
            dibujar_detecciones(frame, predicciones)
            escritor.write(frame)

            if numero % MOSTRAR_PROGRESO_CADA == 0:
                total = f"/{total_estimado}" if total_estimado else ""
                print(f"Fotogramas: {numero}{total} | con detecciones: {fotogramas_con_deteccion}", flush=True)

    except KeyboardInterrupt:
        error_final = "Interrumpido por el usuario"
        print("\nAVISO: Análisis interrumpido. Guardando resultados parciales...")
    except Exception as error:
        error_final = str(error)
        print(f"\nERROR en fotograma {numero}: {error}")
        print("Se guardarán los resultados parciales.")
    finally:
        captura.release()
        escritor.release()
        segundos = round(time.perf_counter() - comienzo, 2)
        finalizado = error_final is None and (total_estimado == 0 or numero == total_estimado)
        informe = {
            "modelo": MODELO,
            "servidor": "Roboflow Inference local (Docker)",
            "video_original": str(VIDEO_ORIGINAL),
            "video_anotado": str(salida_video),
            "umbral_confianza": UMBRAL_CONFIANZA,
            "fps": fps,
            "resolucion": {"ancho": ancho, "alto": alto},
            "fotogramas_estimados": total_estimado,
            "fotogramas_procesados": len(registros),
            "fotogramas_con_detecciones": fotogramas_con_deteccion,
            "detecciones_por_clase": dict(conteo_clases),
            "duracion_procesamiento_segundos": segundos,
            "completo": finalizado,
            "error": error_final,
            "frames": registros,
        }
        salida_json.write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RESULTADOS ===")
    print(f"Estado: {'COMPLETO' if finalizado else 'PARCIAL'}")
    print(f"Fotogramas analizados: {len(registros)}")
    print(f"Fotogramas con detecciones: {fotogramas_con_deteccion}")
    print(f"Detecciones por clase: {dict(conteo_clases)}")
    print(f"MP4: {salida_video}")
    print(f"JSON: {salida_json}")
    if error_final:
        print(f"Aviso: {error_final}")


if __name__ == "__main__":
    main()
