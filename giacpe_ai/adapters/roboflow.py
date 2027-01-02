"""Adaptador de Roboflow que normaliza clases a tipos de alerta del dominio."""

from __future__ import annotations

from pathlib import Path

from ..domain import AnalysisJob, ModelResult, Signal
from ..tracking import Observation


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
        return self.analyze_with_progress(video_path, job, lambda second, observations: None)

    def analyze_with_progress(self, video_path: Path, job: AnalysisJob, on_frame) -> ModelResult:
        from Guardian_Roboflow_Video import analizar_video

        observations = []

        def collect(frame):
            frame_observations = []
            for prediction in frame["predictions"]:
                alert_type = _CLASS_TO_ALERT.get(str(prediction.get("class", "")).strip().lower())
                if alert_type:
                    x, y = float(prediction["x"]), float(prediction["y"])
                    w, h = float(prediction["width"]), float(prediction["height"])
                    if w <= 0 or h <= 0:
                        raise ValueError("Invalid detection bounding box")
                    confidence = prediction.get("confidence")
                    frame_observations.append(Observation(alert_type, float(frame["second"]),
                                                          (x-w/2, y-h/2, x+w/2, y+h/2),
                                                          float(confidence) if confidence is not None else None,
                                                          int(frame["frame"]) - 1 if "frame" in frame else None))
            observations.extend(frame_observations)
            on_frame(float(frame["second"]), tuple(frame_observations))
        result = analizar_video(video_path, frame_callback=collect)
        if not result["complete"]:
            raise RuntimeError(result["error"] or "Roboflow no terminó de procesar el vídeo")
        return ModelResult(
            model_id=self.model_id,
            observations=tuple(observations),
            duration_seconds=result["framesProcessed"] / result["fps"],
            metrics={
                "framesProcessed": result.get("framesProcessed", 0),
                "framesWithDetections": result.get("framesWithDetections", 0),
            },
        )
