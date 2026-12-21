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
    gateway = SpringHttpGateway.from_env()
    try:
        gateway.update_job_status(job, {"status": "RUNNING"})
        result = AnalysisCoordinator(configured_analyzers(), gateway).process(job)
        gateway.update_job_status(job, {"status": "SUCCEEDED", "result": result})
    except Exception as error:
        gateway.update_job_status(job, {
            "status": "FAILED",
            "error": str(error)[:500],
        })
        raise
    return result


def main() -> None:
    raw = sys.stdin.read()
    if not raw.strip():
        raise SystemExit("Se esperaba un analysis-job JSON por stdin")
    print(json.dumps(run_payload(json.loads(raw)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
