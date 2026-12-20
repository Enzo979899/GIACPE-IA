"""Cliente HTTP saliente hacia Spring Boot.

No contiene lógica de alertas: solo transporte y autenticación. La persistencia
de vídeos, evidencias, alertas e informes sigue siendo responsabilidad de Spring.
"""

from __future__ import annotations

import json
import os
import ssl
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import UUID

from .domain import AnalysisJob, Evidence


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
    def from_env(cls) -> "SpringHttpGateway":
        base_url = os.environ.get("SPRING_BASE_URL", "").strip()
        token = os.environ.get("SPRING_CAMERA_TOKEN", os.environ.get("SPRING_API_TOKEN", "")).strip()
        if not base_url or not token:
            raise RuntimeError("SPRING_BASE_URL y SPRING_CAMERA_TOKEN son obligatorios")
        return cls(
            base_url=base_url,
            token=token,
            timeout_seconds=float(os.environ.get("SPRING_TIMEOUT_SECONDS", "60")),
            verify_tls=os.environ.get("SPRING_VERIFY_TLS", "true").lower() not in {"0", "false", "no"},
        )

    def download_video(self, job: AnalysisJob, destination: Path) -> None:
        headers = {}
        if job.video_token:
            headers["Authorization"] = f"Bearer {job.video_token}"
        self._request_to_file(job.video_download_url, headers, destination)

    def send_detection_event(self, payload: dict) -> None:
        url = os.environ.get("SPRING_DETECTION_EVENTS_URL", f"{self.base_url}/api/detection-events")
        self._request_json(url, payload)

    def update_job_status(self, job: AnalysisJob, payload: dict) -> None:
        url = os.environ.get(
            "SPRING_JOB_STATUS_URL_TEMPLATE",
            f"{self.base_url}/api/video-analysis/jobs/{{job_id}}/status",
        ).format(job_id=job.job_id)
        self._request_json(url, payload, token=job.video_token, method="PUT")

    def upload_evidence(self, event_id: UUID, evidence: Evidence) -> None:
        evidence_type = evidence.kind.lower()
        url = os.environ.get(
            "SPRING_EVIDENCE_URL_TEMPLATE",
            f"{self.base_url}/api/detection-events/{{event_id}}/evidence/{{evidence_type}}",
        ).format(event_id=event_id, evidence_type=evidence_type)
        request = Request(
            url,
            data=evidence.content,
            headers=self._headers({"Content-Type": evidence.media_type}),
            method=os.environ.get("SPRING_EVIDENCE_METHOD", "POST").upper(),
        )
        self._open(request)

    def _request_json(self, url: str, payload: dict, token: str | None = None,
                      method: str = "POST") -> None:
        request = Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self._headers({"Content-Type": "application/json"}, token=token),
            method=method,
        )
        self._open(request)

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
            raise RuntimeError(f"Spring respondió HTTP {error.code}: {detail}") from error
        except URLError as error:
            raise RuntimeError(f"No se puede conectar con Spring: {error.reason}") from error
