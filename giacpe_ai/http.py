"""Entrada HTTP mínima para trabajos enviados por Spring."""

from __future__ import annotations

import json
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .domain import AnalysisJob
from .infrastructure import SpringHttpGateway
from .worker import run_payload


class AnalysisJobHandler(BaseHTTPRequestHandler):
    server_version = "GIACPE-AI/1"

    def do_POST(self) -> None:  # noqa: N802 - API de http.server
        if self.path != "/api/analysis-jobs":
            self._respond(404, {"error": "Not found"})
            return
        if "Transfer-Encoding" in self.headers or "Content-Length" not in self.headers:
            self._respond(411, {"error": "Content-Length required"})
            return
        try:
            gateway = SpringHttpGateway.from_env()
        except RuntimeError as error:
            self._respond(503, {"error": str(error)})
            return
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length <= 65536:
                raise ValueError("Invalid job envelope size")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict) or payload.get("schemaVersion") != "1":
                raise ValueError("Expected analysis-job v1")
            job = AnalysisJob.from_dict(payload)
            job_id = str(job.job_id)
            expected_url = f"{gateway.base_url}/api/video-analysis/jobs/{job_id}/video"
            if job.video_download_url != expected_url or not job.video_token:
                raise ValueError("Expected the authenticated Spring video URL for this job")
        except (ValueError, KeyError, TypeError) as error:
            self._respond(400, {"error": str(error)})
            return

        threading.Thread(target=self._run, args=(payload,), daemon=True).start()
        self._respond(202, {"jobId": job_id, "status": "ACCEPTED"})

    def _run(self, payload: dict[str, Any]) -> None:
        try:
            run_payload(payload)
        except Exception as error:  # the worker reports the failure to Spring
            print(f"Analysis job failed: {error}", flush=True)

    def _respond(self, status: int, payload: dict[str, Any]) -> None:
        content = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format: str, *args: object) -> None:
        print(format % args, flush=True)


def main() -> None:
    host = os.environ.get("GIACPE_AI_HOST", socket.gethostbyname(socket.gethostname()))
    port = int(os.environ.get("GIACPE_AI_PORT", "8090"))
    with ThreadingHTTPServer((host, port), AnalysisJobHandler) as server:
        print(f"GIACPE AI listening on internal address {host}:{port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
