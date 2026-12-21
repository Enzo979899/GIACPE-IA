"""Adaptador de Roboflow que normaliza clases a tipos de alerta del dominio."""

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


class RoboflowAnalyzer:
    model_id = "roboflow"

    def analyze(self, video_path: Path, job: AnalysisJob) -> ModelResult:
        from Guardian_Roboflow_Video import analizar_video

        result = analizar_video(video_path)
        if not result["complete"]:
            raise RuntimeError(result["error"] or "Roboflow no terminó de procesar el vídeo")
        signals = []
        for label, count in result.get("detectionsByClass", {}).items():
            alert_type = _CLASS_TO_ALERT.get(label.strip().lower())
            if alert_type:
                signals.append(Signal(
                    detection_type=alert_type,
                    confidence=1.0,
                    source=self.model_id,
                    details={"detections": count},
                ))
        return ModelResult(
            model_id=self.model_id,
            signals=tuple(signals),
            metrics={
                "framesProcessed": result.get("framesProcessed", 0),
                "framesWithDetections": result.get("framesWithDetections", 0),
            },
        )
