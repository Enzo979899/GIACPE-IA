"""Puertos del caso de uso. Los adaptadores concretos viven fuera de aquí."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol
from uuid import UUID

from .domain import AnalysisJob, Evidence, ModelResult


class Analyzer(Protocol):
    model_id: str

    def analyze(self, video_path: Path, job: AnalysisJob) -> ModelResult:
        """Analiza un vídeo temporal y devuelve un resultado normalizado."""


class SpringGateway(Protocol):
    def download_video(self, job: AnalysisJob, destination: Path) -> None:
        """Descarga el vídeo propiedad de Spring al directorio temporal."""

    def send_detection_event(self, payload: dict) -> None:
        """Envía un evento compatible con /api/detection-events."""

    def upload_evidence(self, event_id: UUID, evidence: Evidence) -> None:
        """Entrega una evidencia a Spring para que este la persista."""

    def upload_unassociated_evidence(self, item: dict) -> None:
        """Conserva una evidencia que aún no puede asociarse de forma segura."""
