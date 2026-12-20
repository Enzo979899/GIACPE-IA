"""Adaptador de Qwen3-VL como proveedor de contexto, nunca de prioridad."""

from __future__ import annotations

from pathlib import Path

from ..domain import AnalysisJob, ContextDocument, ModelResult


class QwenContextAnalyzer:
    model_id = "qwen3-vl-2b-instruct"

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir

    def analyze(self, video_path: Path, job: AnalysisJob) -> ModelResult:
        from Guardian_Qwen3_Analisis_Contexto import analizar_video

        result = analizar_video(video_path, self.model_dir)
        return ModelResult(
            model_id=self.model_id,
            context_document=ContextDocument(
                document_type=result["documentType"],
                payload=result["payload"],
            ),
            metrics=result.get("metrics", {}),
        )
