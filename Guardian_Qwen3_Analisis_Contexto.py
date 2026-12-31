"""Adaptador heredado para análisis contextual con Qwen3-VL.

El vídeo se recibe como entrada temporal y el resultado se devuelve en memoria.
Este módulo no crea carpetas, fotogramas, TXT ni JSON. La persistencia final
corresponde a Spring.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from giacpe_ai.sampling import sample_frame_indices

BASE = Path(os.getenv("GIACPE_BASE", Path(__file__).resolve().parent))
MODEL_DIR = BASE / "models" / "Qwen3-VL-2B-Instruct"
NUM_FRAMES = 8
MAX_WIDTH = 512

PROMPT = """
Eres un analista visual de escenas para Guardian IA.

Recibirás 8 imágenes ordenadas cronológicamente que representan distintos
momentos de una misma grabación. Comprende la situación general sin buscar
incidentes a toda costa. Identifica la actividad principal, comprueba indicios
visuales concretos de agresión física, armas, caídas u otros incidentes y no
inventes movimientos, identidades ni intenciones. Las propuestas de otros modelos
son hipótesis, no hechos; contrástalas con lo visible. Si la imagen no permite
decidir con suficiente claridad, indica INDETERMINADO.

RESPONDE EN ESPAÑOL, BREVEMENTE, CON ESTE FORMATO:

SITUACIÓN GENERAL:
Describe en 2 o 3 frases qué está ocurriendo.

ACTIVIDAD PRINCIPAL:
Identifica la acción predominante.

INDICIOS DE INCIDENTE:
Indica SÍ, NO o INDETERMINADO y describe solo la evidencia concreta.

VALORACIÓN:
Elige SIN_INDICIOS, POSIBLE_INCIDENTE o INDETERMINADO.

TIPOS_CONFIRMADOS:
Escribe solo tipos de la lista de propuestas que estén respaldados por la
imagen, separados por comas. Si no hay ninguno, escribe NINGUNO. No conviertas
una propuesta en confirmación sin evidencia visual.

MOMENTO_INICIO_APROXIMADO:
Escribe en segundos el primer momento en el que el tipo confirmado se ve
claramente en el vídeo. No uses el primer momento propuesto por otro detector
si la imagen no lo respalda. Si no puedes determinarlo con claridad, escribe
INDETERMINADO.

JUSTIFICACIÓN:
Explica brevemente la valoración.
"""


def extract_sample_frames(video_path: Path, candidate_seconds=()) -> tuple[list[tuple[float, Image.Image]], float, int]:
    """Extrae imágenes en memoria; nunca las escribe en disco."""

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el vídeo: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total <= 0:
            raise RuntimeError("El vídeo no proporciona FPS o fotogramas válidos")
        indices = sample_frame_indices(total, fps, candidate_seconds, NUM_FRAMES)
        sample = []
        for position, frame_number in enumerate(indices, 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"No se pudo leer el fotograma {frame_number + 1}")
            height, width = frame.shape[:2]
            if width > MAX_WIDTH:
                factor = MAX_WIDTH / width
                frame = cv2.resize(frame, (MAX_WIDTH, round(height * factor)), interpolation=cv2.INTER_AREA)
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            second = frame_number / fps
            sample.append((second, image))
            print(f"Muestra {position}/{len(indices)}: {second:.2f} s", file=sys.stderr, flush=True)
        return sample, fps, total
    finally:
        cap.release()


def analizar_video(video_path: Path, model_dir: Path = MODEL_DIR, detector_context=None, candidate_seconds=()) -> dict:
    """Devuelve un documento contextual sin producir ningún archivo local."""

    if not video_path.is_file():
        raise FileNotFoundError(f"No existe el vídeo: {video_path}")
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Falta config.json del modelo en: {model_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no disponible; Qwen está configurado para la GPU NVIDIA")

    start = time.perf_counter()
    samples, fps, total = extract_sample_frames(video_path, candidate_seconds)
    content = [{"type": "text", "text": PROMPT}]
    if detector_context:
        content.append({"type": "text", "text": "Propuestas no verificadas de otros detectores: "
                        + json.dumps(detector_context, ensure_ascii=False)})
    for index, (seconds, image) in enumerate(samples, 1):
        content.append({"type": "text", "text": f"Fotograma {index} (tiempo aproximado: {seconds:.2f} segundos):"})
        content.append({"type": "image", "image": image})

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_dir), dtype=torch.float16, device_map="auto", attn_implementation="sdpa", local_files_only=True
    ).eval()
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    messages = [{"role": "user", "content": content}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    start_generate = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=800, do_sample=False)
    answer = processor.batch_decode(
        output_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]
    return {
        "modelId": "Qwen3-VL-2B-Instruct",
        "documentType": "qwen.context.es.v1",
        "payload": {"text": answer},
        "metrics": {
            "fpsOriginal": fps,
            "framesOriginal": total,
            "framesSampled": len(samples),
            "sampledSeconds": [round(t, 3) for t, _ in samples],
            "generationSeconds": round(time.perf_counter() - start_generate, 2),
            "totalSeconds": round(time.perf_counter() - start, 2),
            "vramAllocatedGb": round(torch.cuda.memory_allocated(0) / 1024**3, 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Análisis contextual Qwen3-VL sin persistencia local")
    parser.add_argument("--video", type=Path, required=True, help="Vídeo descargado temporalmente por el worker")
    args = parser.parse_args()
    print(json.dumps(analizar_video(args.video), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
