"""Captura puntual del fotograma de origen para una situación."""

from __future__ import annotations

import base64
from pathlib import Path


def initial_capture(video: Path, second: float) -> dict:
    """Devuelve una imagen JPEG o un fallo explícito compatible con Spring."""
    try:
        import cv2
        capture = cv2.VideoCapture(str(video))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not 0 < fps <= 240:
                raise ValueError("Invalid video or frame rate")
            capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(second * fps)))
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError("Cannot decode requested frame")
            height, width = frame.shape[:2]
            if width * height > 12_000_000:
                scale = (12_000_000 / (width * height)) ** 0.5
                frame = cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))))
            for quality in (85, 65, 45):
                ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if ok and len(encoded) <= 2 * 1024 * 1024:
                    return {"mediaType": "image/jpeg", "contentBase64": base64.b64encode(encoded.tobytes()).decode("ascii")}
            raise ValueError("Cannot encode an image within the size limit")
        finally:
            capture.release()
    except Exception:
        return {"failure": "GENERATION_FAILED"}
