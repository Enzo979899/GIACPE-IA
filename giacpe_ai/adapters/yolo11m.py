"""Adaptador opcional de YOLO11m que no escribe vídeo ni JSON."""

from __future__ import annotations

from pathlib import Path

from ..domain import AnalysisJob, ModelResult, Signal


_CLASS_TO_ALERT = {
    "gun": "GUN",
    "weapon": "GUN",
    "pistol": "GUN",
    "rifle": "GUN",
    "smoke": "SMOKE",
    "fire": "FIRE",
    "flame": "FIRE",
    "fall": "FALL",
    "assault": "ASSAULT",
}


class Yolo11mAnalyzer:
    model_id = "yolo11m"

    def __init__(self, model_path: Path, confidence: float = 0.5):
        self.model_path = model_path
        self.confidence = confidence

    def analyze(self, video_path: Path, job: AnalysisJob) -> ModelResult:
        from ultralytics import YOLO

        model = YOLO(str(self.model_path))
        best: dict[str, float] = {}
        frame_count = 0
        for result in model.predict(source=str(video_path), conf=self.confidence, stream=True, verbose=False):
            frame_count += 1
            names = result.names
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                label = str(names[class_id]).strip().lower()
                alert_type = _CLASS_TO_ALERT.get(label)
                if alert_type:
                    best[alert_type] = max(best.get(alert_type, 0.0), confidence)

        signals = tuple(
            Signal(
                detection_type=alert_type,
                confidence=confidence,
                source=self.model_id,
                details={"framesProcessed": frame_count},
            )
            for alert_type, confidence in sorted(best.items())
        )
        return ModelResult(model_id=self.model_id, signals=signals, metrics={"framesProcessed": frame_count})
