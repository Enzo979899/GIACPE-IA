"""Tipos del dominio del pipeline de análisis.

Estos tipos no conocen YOLO, Qwen, Roboflow ni Spring. Esa separación permite
cambiar un modelo o el formato del documento contextual sin reescribir el
coordinador.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping
from uuid import UUID, uuid4

from .tracking import Observation


@dataclass(frozen=True)
class AnalysisJob:
    """Trabajo enviado por Spring.

    El vídeo pertenece a Spring. Python solo recibe una URL temporal o
    autorizada y lo descarga a un directorio temporal durante el análisis.
    """

    job_id: UUID
    camera_id: UUID
    video_id: UUID
    video_download_url: str
    video_token: str | None = None
    situation_id: UUID | None = None
    requested_models: tuple[str, ...] = ()
    detection_policy: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AnalysisJob":
        return cls(
            job_id=UUID(str(value["jobId"])),
            camera_id=UUID(str(value["cameraId"])),
            video_id=UUID(str(value["videoId"])),
            video_download_url=str(value["videoDownloadUrl"]),
            video_token=value.get("videoToken"),
            situation_id=UUID(str(value["situationId"])) if value.get("situationId") else None,
            requested_models=tuple(value.get("requestedModels", ())),
            detection_policy=value.get("detectionPolicy", {}),
            metadata=value.get("metadata", {}),
        )


@dataclass(frozen=True)
class Signal:
    """Señal normalizada por cualquier modelo detector."""

    detection_type: str
    confidence: float
    source: str
    alert_candidate: bool = True
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ContextDocument:
    """Resultado contextual intercambiable (texto, JSON, documento futuro...)."""

    document_type: str
    payload: Any


@dataclass(frozen=True)
class Evidence:
    """Evidencia en memoria, pendiente de entrega a Spring."""

    media_type: str
    content: bytes
    kind: str = "INITIAL_CAPTURE"
    observation: Observation | None = None
    source: str | None = None


@dataclass(frozen=True)
class ModelResult:
    model_id: str
    signals: tuple[Signal, ...] = ()
    context_document: ContextDocument | None = None
    evidence: tuple[Evidence, ...] = ()
    metrics: Mapping[str, Any] = field(default_factory=dict)
    observations: tuple[Observation, ...] = ()
    duration_seconds: float | None = None
    review_decision: str | None = None


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def new_event_id() -> UUID:
    return uuid4()
