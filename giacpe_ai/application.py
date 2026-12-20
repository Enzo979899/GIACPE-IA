"""Caso de uso principal: ejecutar modelos y notificar a Spring."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Iterable
from uuid import UUID

from .domain import AnalysisJob, Evidence, ModelResult, Signal, new_event_id, now_utc
from .ports import Analyzer, SpringGateway


DETECTION_TYPES = {"GUN", "SMOKE", "FIRE", "FALL", "ASSAULT"}


class AnalysisCoordinator:
    """Orquesta modelos intercambiables sin conocer su implementación."""

    def __init__(self, analyzers: Iterable[Analyzer], spring: SpringGateway):
        self._analyzers = tuple(analyzers)
        self._spring = spring

    def process(self, job: AnalysisJob) -> dict:
        """Procesa un trabajo sin dejar vídeos ni resultados en el contenedor."""

        with tempfile.TemporaryDirectory(prefix=f"giacpe-{job.job_id}-") as temporary:
            video_path = Path(temporary) / f"{job.video_id}.video"
            self._spring.download_video(job, video_path)
            results = self._run_analyzers(video_path, job)

        signals = self._detector_signals(results)
        if not signals:
            return {
                "jobId": str(job.job_id),
                "status": "NO_ALERT_CANDIDATE",
                "models": [result.model_id for result in results],
                "contextDocuments": self._context_documents(results),
            }

        event_id = new_event_id()
        situation_id = job.situation_id or event_id
        primary = max(signals, key=lambda signal: signal.confidence)
        payload = self._event_payload(job, event_id, situation_id, primary)
        self._spring.send_detection_event(payload)

        for evidence in self._evidence(results):
            self._spring.upload_evidence(event_id, evidence)

        return {
            "jobId": str(job.job_id),
            "eventId": str(event_id),
            "situationId": str(situation_id),
            "status": "ALERT_SENT",
            "detectionType": primary.detection_type,
            "models": [result.model_id for result in results],
            "contextDocuments": self._context_documents(results),
        }

    def _run_analyzers(self, video_path: Path, job: AnalysisJob) -> tuple[ModelResult, ...]:
        requested = set(job.requested_models)
        selected = (
            analyzer
            for analyzer in self._analyzers
            if not requested or analyzer.model_id in requested
        )
        return tuple(analyzer.analyze(video_path, job) for analyzer in selected)

    @staticmethod
    def _detector_signals(results: Iterable[ModelResult]) -> tuple[Signal, ...]:
        return tuple(
            signal
            for result in results
            for signal in result.signals
            if signal.alert_candidate and signal.detection_type.upper() in DETECTION_TYPES
        )

    @staticmethod
    def _evidence(results: Iterable[ModelResult]) -> tuple[Evidence, ...]:
        return tuple(evidence for result in results for evidence in result.evidence)

    @staticmethod
    def _context_documents(results: Iterable[ModelResult]) -> list[dict]:
        return [
            {"documentType": result.context_document.document_type, "payload": result.context_document.payload}
            for result in results
            if result.context_document is not None
        ]

    @staticmethod
    def _event_payload(
        job: AnalysisJob, event_id: UUID, situation_id: UUID, signal: Signal
    ) -> dict:
        # La prioridad no se envía: Spring la calcula con su propia política.
        return {
            "eventId": str(event_id),
            "situationId": str(situation_id),
            "kind": "INICIO",
            "sequence": {"number": 1},
            "cameraId": str(job.camera_id),
            "detectionType": signal.detection_type.upper(),
            "detectedAt": now_utc(),
        }


class RecordingSpringGateway:
    """Gateway útil para pruebas locales; no persiste vídeos ni resultados."""

    def __init__(self):
        self.events: list[dict] = []
        self.evidence: list[tuple[UUID, Evidence]] = []

    def download_video(self, job: AnalysisJob, destination: Path) -> None:
        raise RuntimeError("RecordingSpringGateway no descarga vídeos; úsalo con process_path en pruebas")

    def send_detection_event(self, payload: dict) -> None:
        self.events.append(payload)

    def upload_evidence(self, event_id: UUID, evidence: Evidence) -> None:
        self.evidence.append((event_id, evidence))
