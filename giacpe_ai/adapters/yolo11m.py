"""Adaptador opcional de YOLO11m que no escribe vídeo ni JSON."""

from __future__ import annotations

from pathlib import Path

from ..domain import AnalysisJob, ModelResult, Signal
from ..tracking import Observation
from ..video_timing import frame_seconds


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
        return self.analyze_with_progress(video_path, job, lambda second, observations: None)

    def analyze_with_progress(self, video_path: Path, job: AnalysisJob, on_frame) -> ModelResult:
        from ultralytics import YOLO
        import cv2

        model = YOLO(str(self.model_path))
        capture = cv2.VideoCapture(str(video_path))
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS))
        finally:
            capture.release()
        if not 0 < fps <= 240:
            raise ValueError("Cannot determine video frame rate")
        observations = []
        frame_count = 0
        times = frame_seconds(video_path, fps)
        last_second = 0.0
        try:
            for result in model.predict(source=str(video_path), conf=self.confidence, stream=True, verbose=False):
                second = next(times, frame_count / fps)
                frame_count += 1
                last_second = max(last_second, second)
                names = result.names
                frame_observations = []
                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    label = str(names[class_id]).strip().lower()
                    alert_type = _CLASS_TO_ALERT.get(label)
                    if alert_type:
                        coords = tuple(float(value) for value in box.xyxy[0].tolist())
                        frame_observations.append(Observation(alert_type, second, coords,
                                                              float(box.conf[0].item()), frame_count - 1))
                observations.extend(frame_observations)
                on_frame(second, tuple(frame_observations))
        finally:
            times.close()

        return ModelResult(model_id=self.model_id, observations=tuple(observations),
                           duration_seconds=max(last_second, frame_count / fps),
                           metrics={"framesProcessed": frame_count})
