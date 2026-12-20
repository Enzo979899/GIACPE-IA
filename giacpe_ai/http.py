"""Entrada HTTP mínima para trabajos enviados por Spring."""

from __future__ import annotations

import json
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .worker import run_payload


class AnalysisJobHandler(BaseHTTPRequestHandler):
    server_version = "GIACPE-AI/1"

    def do_POST(self) -> None:  # noqa: N802 - API de http.server
        if self.path != "/api/analysis-jobs":
            self._respond(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            job_id = str(payload["jobId"])
            if not payload.get("videoDownloadUrl") or not payload.get("videoToken"):
                raise ValueError("videoDownloadUrl and videoToken are required")
        except (ValueError, KeyError, json.JSONDecodeError) as error:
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
