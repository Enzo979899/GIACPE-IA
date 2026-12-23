"""Entrada HTTP mínima para trabajos enviados por Spring."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from uuid import UUID

from .domain import AnalysisJob
from .infrastructure import SpringHttpGateway
from .worker import run_payload
from .outbox import PendingEventStore


class JobRunner:
    """Coordina la ejecución y recuperación dentro de un único proceso worker."""

    def __init__(self, store: PendingEventStore):
        self.store = store
        self._active: set[UUID] = set()
        self._lock = threading.Lock()

    def _start(self, job_id: UUID, action) -> None:
        with self._lock:
            if job_id in self._active:
                return
            self._active.add(job_id)

        def guarded():
            try:
                action()
            except Exception:
                # Mantener el trabajo pendiente; no registrar tokens ni imágenes.
                print(f"Pending analysis recovery for job {job_id}", flush=True)
            finally:
                with self._lock:
                    self._active.discard(job_id)

        try:
            threading.Thread(target=guarded, daemon=True).start()
        except Exception:
            with self._lock:
                self._active.discard(job_id)
            raise

    def submit(self, payload: dict[str, Any]) -> None:
        self.store.remember_job(payload)
        job_id = UUID(str(payload["jobId"]))
        self._start(job_id, lambda: run_payload(payload))

    def recover_once(self) -> None:
        for payload in self.store.pending_jobs():
            job = AnalysisJob.from_dict(payload)
            self._start(job.job_id, lambda item=job:
                        self.store.deliver(item.job_id, SpringHttpGateway.from_job(item)))
        for payload in self.store.accepted_jobs():
            job_id = UUID(str(payload["jobId"]))
            if self.store.has_job(job_id):
                continue

            def resume(saved=payload, identifier=job_id):
                gateway = SpringHttpGateway.from_env(UUID(str(saved["cameraId"])))
                recovery = gateway.recover_job(identifier)
                if recovery["status"] == "TERMINAL":
                    self.store.forget_job(identifier)
                    return
                run_payload({**saved, "videoToken": recovery["videoToken"]})

            self._start(job_id, resume)


def recover_pending(runner: JobRunner, interval_seconds: float = 10.0) -> None:
    while True:
        try:
            runner.recover_once()
        except Exception:
            print("Unable to read pending analysis jobs", flush=True)
        time.sleep(interval_seconds)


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
            gateway = SpringHttpGateway.from_env(require_token=False)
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
        except RuntimeError:
            self._respond(503, {"error": "Las credenciales internas del trabajo no están configuradas"})
            return

        try:
            self.server.runner.submit(payload)
        except ValueError:
            self._respond(409, {"error": "Job identifier already has different data"})
            return
        except Exception:
            self._respond(503, {"error": "Unable to persist the analysis job"})
            return
        self._respond(202, {"jobId": job_id, "status": "ACCEPTED"})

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
    store = PendingEventStore.from_env()
    with store.worker_lock():
        runner = JobRunner(store)
        with ThreadingHTTPServer((host, port), AnalysisJobHandler) as server:
            server.runner = runner
            threading.Thread(target=recover_pending, args=(runner,), daemon=True).start()
            print(f"GIACPE AI listening on internal address {host}:{port}", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    main()
