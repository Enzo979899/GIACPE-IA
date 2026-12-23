"""Ejecuta trabajos recibidos de Spring por HTTP o por stdin."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from .adapters.qwen import QwenContextAnalyzer
from .adapters.roboflow import RoboflowAnalyzer
from .adapters.yolo11m import Yolo11mAnalyzer
from .application import AnalysisCoordinator
from .domain import AnalysisJob
from .infrastructure import SpringHttpGateway
from .outbox import PendingEventStore


def configured_analyzers():
    model_root = Path(os.environ.get("GIACPE_MODEL_DIR", "/app/models"))
    names = {
        item.strip().lower()
        for item in os.environ.get("GIACPE_ANALYZERS", "yolo11m,roboflow,qwen").split(",")
        if item.strip()
    }
    analyzers = []
    if "yolo11m" in names:
        analyzers.append(Yolo11mAnalyzer(
            model_root / "yolo11m.pt",
            confidence=float(os.environ.get("YOLO_CONFIDENCE", "0.50")),
        ))
    if "roboflow" in names:
        analyzers.append(RoboflowAnalyzer())
    if "qwen" in names:
        analyzers.append(QwenContextAnalyzer(model_root / "Qwen3-VL-2B-Instruct"))
    return analyzers


def run_payload(payload: dict) -> dict:
    job = AnalysisJob.from_dict(payload)
    gateway = SpringHttpGateway.from_job(AnalysisJob.from_dict(payload))
    outbox = None
    started = False
    try:
        gateway = SpringHttpGateway.from_job(job)
        outbox = PendingEventStore.from_env()
        if outbox.has_job(job.job_id):
            try:
                outbox.deliver(job.job_id, gateway)
                return {"jobId": str(job.job_id), "status": "DELIVERY_RECOVERED"}
            except Exception:
                return {"jobId": str(job.job_id), "status": "DELIVERY_PENDING"}
        gateway.update_job_status(job, {"status": "RUNNING"})
        started = True
        coordinator = AnalysisCoordinator(configured_analyzers(), gateway, outbox)
        result = coordinator.process(job)
        if coordinator.delivery_queued:
            try:
                outbox.deliver(job.job_id, gateway)
            except Exception:
                # El lote está confirmado en disco. El recuperador volverá a
                # enviarlo; no marcamos el trabajo como fallido ni completado.
                return {**result, "deliveryStatus": "PENDING"}
        else:
            gateway.update_job_status(job, {"status": "SUCCEEDED", "result": result})
            outbox.forget_job(job.job_id)
    except Exception as error:
        if outbox is not None:
            try:
                if outbox.has_job(job.job_id):
                    return {"jobId": str(job.job_id), "status": "DELIVERY_PENDING"}
            except Exception:
                # El estado de la cola es incierto: no invalidar una entrega durable.
                return {"jobId": str(job.job_id), "status": "DELIVERY_PENDING"}
        if started:
            gateway.update_job_status(job, {"status": "FAILED", "error": str(error)[:500]})
            if outbox is not None:
                outbox.forget_job(job.job_id)
        raise
    return result


def main() -> None:
    raw = sys.stdin.read()
    if not raw.strip():
        raise SystemExit("Se esperaba un analysis-job JSON por stdin")
    with PendingEventStore.from_env().worker_lock():
        print(json.dumps(run_payload(json.loads(raw)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
