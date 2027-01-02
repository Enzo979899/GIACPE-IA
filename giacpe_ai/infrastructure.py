"""Cliente HTTP saliente hacia Spring Boot.

No contiene lógica de alertas: solo transporte y autenticación. La persistencia
de vídeos, evidencias, alertas e informes sigue siendo responsabilidad de Spring.
"""

from __future__ import annotations

import json
import os
import ssl
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import UUID

from .domain import AnalysisJob, Evidence


class SpringRequestError(RuntimeError):
    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class SpringHttpGateway:
    def __init__(
        self,
        base_url: str,
        token: str,
        timeout_seconds: float = 60.0,
        verify_tls: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout_seconds = timeout_seconds
        self.verify_tls = verify_tls

    @classmethod
    def from_env(cls, camera_id: UUID | None = None, require_token: bool = True) -> "SpringHttpGateway":
        base_url = os.environ.get("SPRING_BASE_URL", "").strip()
        token = os.environ.get("SPRING_CAMERA_TOKEN", os.environ.get("SPRING_API_TOKEN", "")).strip()
        raw_tokens = os.environ.get("SPRING_CAMERA_TOKENS_JSON", "").strip()
        if raw_tokens:
            try:
                parsed = json.loads(raw_tokens)
                if not isinstance(parsed, dict) or not parsed:
                    raise ValueError("Expected a non-empty object")
                tokens = {str(UUID(key)): value for key, value in parsed.items()}
                if any(not isinstance(value, str) or not value.strip() for value in tokens.values()):
                    raise ValueError("Expected a non-empty token")
            except (ValueError, TypeError, AttributeError) as error:
                raise RuntimeError("SPRING_CAMERA_TOKENS_JSON no es válido") from error
            if camera_id is not None:
                token = tokens.get(str(camera_id), "").strip()
                if not token:
                    raise RuntimeError("No hay token configurado para la cámara del trabajo")
        if not base_url or (require_token and not token and not (raw_tokens and camera_id is None)):
            raise RuntimeError("SPRING_BASE_URL y un token de cámara son obligatorios")
        return cls(
            base_url=base_url,
            token=token,
            timeout_seconds=float(os.environ.get("SPRING_TIMEOUT_SECONDS", "60")),
            verify_tls=os.environ.get("SPRING_VERIFY_TLS", "true").lower() not in {"0", "false", "no"},
        )

    @classmethod
    def from_job(cls, job: AnalysisJob) -> "SpringHttpGateway":
        base_url = os.environ.get("SPRING_BASE_URL", "").strip()
        if not base_url or not job.video_token:
            raise RuntimeError("El trabajo de vídeo no contiene credenciales internas")
        gateway = cls(base_url=base_url, token=job.video_token,
                      timeout_seconds=float(os.environ.get("SPRING_TIMEOUT_SECONDS", "60")),
                      verify_tls=os.environ.get("SPRING_VERIFY_TLS", "true").lower() not in {"0", "false", "no"})
        gateway._job_id = job.job_id
        return gateway

    def download_video(self, job: AnalysisJob, destination: Path) -> None:
        headers = {}
        if job.video_token:
            headers["Authorization"] = f"Bearer {job.video_token}"
        self._request_to_file(job.video_download_url, headers, destination)

    def send_detection_event(self, payload: dict) -> None:
        url = os.environ.get("SPRING_DETECTION_EVENTS_URL", f"{self.base_url}/api/detection-events")
        # Se reutiliza el mismo payload (incluido eventId) para que Spring pueda
        # reconocer una petición aceptada cuya respuesta se haya perdido.
        for attempt in range(3):
            try:
                self._request_json(url, payload, headers=self._job_headers())
                return
            except SpringRequestError as error:
                if not error.retryable or attempt == 2:
                    raise
                time.sleep(0.25 * (2 ** attempt))

    def update_job_status(self, job: AnalysisJob, payload: dict) -> None:
        url = os.environ.get(
            "SPRING_JOB_STATUS_URL_TEMPLATE",
            f"{self.base_url}/api/video-analysis/jobs/{{job_id}}/status",
        ).format(job_id=job.job_id)
        self._request_json(url, payload, token=job.video_token, method="PUT")

    def send_visual_detections(self, job: AnalysisJob, sequence: int, payload: list[dict]) -> None:
        url = f"{self.base_url}/api/video-analysis/jobs/{job.job_id}/detections/{sequence}"
        for attempt in range(3):
            try:
                self._request_json(url, payload, token=job.video_token, method="PUT")
                return
            except SpringRequestError as error:
                if not error.retryable or attempt == 2:
                    raise
                time.sleep(0.25 * (2 ** attempt))

    def send_progress(self, job: AnalysisJob, sequence: int, model: str,
                      phase: str, processed_second: float) -> None:
        url = f"{self.base_url}/api/video-analysis/jobs/{job.job_id}/progress"
        payload = {"sequence": sequence, "model": model, "phase": phase,
                   "processedSecond": processed_second}
        for attempt in range(3):
            try:
                self._request_json(url, payload, token=job.video_token, method="PUT")
                return
            except SpringRequestError as error:
                if not error.retryable or attempt == 2:
                    raise
                time.sleep(0.25 * (2 ** attempt))

    def complete_delivery(self, job_id: UUID, result: dict) -> None:
        self._request_json(f"{self.base_url}/api/detection-events/jobs/{job_id}/completion", result,
                           headers=self._job_headers())

    def upload_unassociated_evidence(self, item: dict) -> None:
        url = f"{self.base_url}/api/detection-events/jobs/{item['jobId']}/unassociated-evidence/{item['evidenceId']}"
        payload = {key: item.get(key) for key in ("kind", "mediaType", "source", "observation", "contentBase64")}
        self._request_json(url, payload, method="PUT", headers=self._job_headers())

    def recover_job(self, job_id: UUID) -> dict:
        request = Request(f"{self.base_url}/api/detection-events/jobs/{job_id}/recovery",
                          data=b"", headers=self._headers(), method="POST")
        with self._open(request) as response:
            value = json.load(response)
        if not isinstance(value, dict) or value.get("status") not in {"READY", "TERMINAL"}:
            raise RuntimeError("Invalid analysis recovery response")
        if value["status"] == "READY" and not value.get("videoToken"):
            raise RuntimeError("Recovery response is missing its video token")
        return value

    def upload_evidence(self, event_id: UUID, evidence: Evidence) -> None:
        evidence_type = evidence.kind.upper()
        url = os.environ.get(
            "SPRING_EVIDENCE_URL_TEMPLATE",
            f"{self.base_url}/api/detection-events/{{event_id}}/evidence/{{evidence_type}}",
        ).format(event_id=event_id, evidence_type=evidence_type)
        request = Request(
            url,
            data=evidence.content,
            headers=self._headers({"Content-Type": evidence.media_type, **self._job_headers()}),
            method=os.environ.get("SPRING_EVIDENCE_METHOD", "PUT").upper(),
        )
        self._open(request)

    def _request_json(self, url: str, payload: dict, token: str | None = None,
                      method: str = "POST", headers: dict[str, str] | None = None) -> None:
        request = Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self._headers({"Content-Type": "application/json", **(headers or {})}, token=token),
            method=method,
        )
        self._open(request)

    def _job_headers(self) -> dict[str, str]:
        job_id = getattr(self, "_job_id", None)
        return {"X-GIACPE-Analysis-Job": str(job_id)} if job_id else {}

    def _request_to_file(self, url: str, headers: dict[str, str], destination: Path) -> None:
        request = Request(url, headers=self._headers(headers), method="GET")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self._open(request) as response, destination.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)

    def _headers(self, extra: dict[str, str] | None = None, token: str | None = None) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {token or self.token}", "Accept": "application/json"}
        if extra:
            headers.update(extra)
        return headers

    def _open(self, request: Request):
        context = None if self.verify_tls else ssl._create_unverified_context()
        try:
            return urlopen(request, timeout=self.timeout_seconds, context=context)
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            raise SpringRequestError(f"Spring respondió HTTP {error.code}: {detail}",
                                     retryable=error.code in (408, 429, 500, 502, 503, 504)) from error
        except URLError as error:
            raise SpringRequestError(f"No se puede conectar con Spring: {error.reason}", retryable=True) from error
        except TimeoutError as error:
            raise SpringRequestError("Tiempo de espera agotado al conectar con Spring", retryable=True) from error
