"""Guardian IA: primera prueba de análisis contextual con Qwen3-VL-2B.

Analiza una muestra cronológica de fotogramas de un vídeo mediante
Qwen3-VL-2B-Instruct local. No usa PyAV: extrae fotogramas con OpenCV.

Uso local:
    python Guardian_Qwen3_Analisis_Contexto.py

Opcionalmente, pasa otro vídeo:
    python Guardian_Qwen3_Analisis_Contexto.py --video videos/Conflicto_simulado_con_arma_01.mp4

Dentro de Docker, las rutas se resuelven desde /app.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

BASE = Path(os.getenv("GIACPE_BASE", Path(__file__).resolve().parent))
MODEL_DIR = BASE / "models" / "Qwen3-VL-2B-Instruct"
DEFAULT_VIDEO = BASE / "videos" / "Discusion_normal_01.mp4"
OUTPUT_ROOT = BASE / "results" / "Qwen3_VL" / "Analisis_Contexto"
NUM_FRAMES = 8
MAX_WIDTH = 512

PROMPT = """
Eres un analista visual de escenas para Guardian IA.

Recibirás 8 imágenes ordenadas cronológicamente que
representan distintos momentos de una misma grabación.

Tu objetivo principal es comprender la situación general
que muestran las imágenes, no buscar incidentes a toda costa.

INSTRUCCIONES:

1. Analiza las imágenes como una secuencia de una misma
situación, no como ocho incidentes independientes.

2. Identifica la actividad principal de las personas:
conversar, trabajar, caminar, manipular objetos,
interactuar, enfrentarse, etc.

3. Utiliza el contexto de la escena para interpretar
los objetos. Por ejemplo, una herramienta utilizada
durante un trabajo no debe clasificarse automáticamente
como un arma.

4. Comprueba si existen indicios visuales concretos
de agresión física, armas, caídas u otros incidentes.

5. Si no observas indicios concretos, indícalo.
No recomiendes una revisión únicamente porque existan
detalles que no puedas determinar.

6. No inventes movimientos entre las imágenes.
No tienes audio y desconoces lo que ocurre entre ellas.

7. Evita repeticiones, especulaciones e interpretaciones
sobre las intenciones de las personas.

RESPONDE EN ESPAÑOL, BREVEMENTE, CON ESTE FORMATO:

SITUACIÓN GENERAL:
Describe en 2 o 3 frases qué está ocurriendo en
la escena completa.

ACTIVIDAD PRINCIPAL:
Identifica la acción o actividad predominante.

INDICIOS DE INCIDENTE:
Indica SÍ, NO o INDETERMINADO.
Si existen indicios, describe únicamente la
evidencia visual concreta.

VALORACIÓN:
Elige exactamente una opción:
- SIN_INDICIOS: no se observan indicios concretos.
- POSIBLE_INCIDENTE: existen indicios visuales
  que justificarían una revisión humana.
- INDETERMINADO: las imágenes no permiten distinguir
  entre una situación normal y un posible incidente.

JUSTIFICACIÓN:
Explica brevemente por qué has elegido esa valoración.

No clasifiques como INDETERMINADO una situación
normal simplemente porque no dispongas de todos
los detalles.
"""


def extract_sample_frames(video_path: Path, frames_dir: Path) -> tuple[list[tuple[float, Image.Image]], float, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el vídeo: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total <= 0:
            raise RuntimeError("El vídeo no proporciona FPS o fotogramas válidos")
        # La selección se hace sobre toda la grabación, no sobre 8 fotogramas consecutivos.
        indices = sorted(set(int(round(i)) for i in np.linspace(0, total - 1, NUM_FRAMES)))
        sample = []
        frames_dir.mkdir(parents=True, exist_ok=True)
        for position, frame_number in enumerate(indices, 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"No se pudo leer el fotograma {frame_number + 1}")
            height, width = frame.shape[:2]
            if width > MAX_WIDTH:
                factor = MAX_WIDTH / width
                frame = cv2.resize(frame, (MAX_WIDTH, round(height * factor)), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            second = frame_number / fps
            path = frames_dir / f"fotograma_{position:02d}_{second:05.2f}s.jpg"
            image.save(path, format="JPEG", quality=90)
            sample.append((second, image))
            print(f"  Muestra {position}/{len(indices)}: {second:.2f} s -> {path.name}", flush=True)
        return sample, fps, total
    finally:
        cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Primera prueba de análisis contextual con Qwen3-VL")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    args = parser.parse_args()
    video_path: Path = args.video
    if not video_path.is_file():
        raise FileNotFoundError(f"No existe el vídeo: {video_path}")
    if not (MODEL_DIR / "config.json").is_file():
        raise FileNotFoundError(f"Falta config.json del modelo en: {MODEL_DIR}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no disponible; esta prueba está configurada para la RTX 3060")

    folder = OUTPUT_ROOT / video_path.stem
    frames_dir = folder / "fotogramas"
    folder.mkdir(parents=True, exist_ok=True)
    print("\n=== GUARDIAN: QWEN3-VL - PRIMER ANALISIS CONTEXTUAL ===", flush=True)
    print("Video:", video_path, flush=True)
    print("Modelo:", MODEL_DIR, flush=True)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("\nExtrayendo fotogramas con OpenCV (sin PyAV)...", flush=True)
    start = time.perf_counter()
    samples, fps, total = extract_sample_frames(video_path, frames_dir)

    content = [{"type": "text", "text": PROMPT}]
    for i, (seconds, image) in enumerate(samples, 1):
        content.append({"type": "text", "text": f"Fotograma {i} (tiempo aproximado: {seconds:.2f} segundos):"})
        content.append({"type": "image", "image": image})
    messages = [{"role": "user", "content": content}]

    print("\nCargando Qwen en la GPU...", flush=True)
    # SDPA es compatible con Windows sin instalar FlashAttention 2.
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(MODEL_DIR),
        dtype=torch.float16,
        device_map="auto",
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    print("Modelo cargado. Preparando imagenes...", flush=True)
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    print("Analizando contexto...", flush=True)
    start_generate = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=800, do_sample=False)
    generation_seconds = time.perf_counter() - start_generate
    answer_tokens = output_ids[:, inputs["input_ids"].shape[1]:]
    answer = processor.batch_decode(answer_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    elapsed = time.perf_counter() - start
    allocated_gb = torch.cuda.memory_allocated(0) / 1024**3
    reserved_gb = torch.cuda.max_memory_reserved(0) / 1024**3

    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_txt = folder / f"{video_path.stem}_{now}_interpretacion.txt"
    report_json = folder / f"{video_path.stem}_{now}_resultados.json"
    report_txt.write_text(answer, encoding="utf-8")
    report = {
        "modelo": "Qwen3-VL-2B-Instruct",
        "video": str(video_path),
        "fps_original": fps,
        "frames_originales": total,
        "frames_muestreados": len(samples),
        "segundos_muestreados": [round(t, 3) for t, _ in samples],
        "ancho_maximo_imagen": MAX_WIDTH,
        "prompt": PROMPT,
        "respuesta": answer,
        "segundos_generacion": round(generation_seconds, 2),
        "segundos_totales": round(elapsed, 2),
        "vram_python_asignada_gb": round(allocated_gb, 2),
        "vram_python_pico_reservada_gb": round(reserved_gb, 2),
        "nota": "Ocho fotogramas muestreados; no se analiza cada fotograma ni el audio."
    }
    report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== INTERPRETACION ===\n" + answer, flush=True)
    print("\n=== RESULTADOS ===", flush=True)
    print(f"Generacion: {generation_seconds:.2f} s | Total: {elapsed:.2f} s", flush=True)
    print(f"VRAM Python asignada: {allocated_gb:.2f} GB | Pico reservada: {reserved_gb:.2f} GB", flush=True)
    print("TXT:", report_txt, flush=True)
    print("JSON:", report_json, flush=True)
    print("Fotogramas:", frames_dir, flush=True)


if __name__ == "__main__":
    main()
