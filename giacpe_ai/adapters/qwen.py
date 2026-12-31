"""Adaptador de Qwen3-VL como proveedor de contexto, nunca de prioridad."""

from __future__ import annotations

from pathlib import Path
import math
import re

from ..domain import AnalysisJob, ContextDocument, ModelResult, Signal


_VERDICT = re.compile(r"(?im)^\s*VALORACI[ÓO]N\s*:\s*(SIN_INDICIOS|POSIBLE_INCIDENTE|INDETERMINADO)\s*$")
_CONFIRMED_TYPES = re.compile(r"(?im)^[ \t]*TIPOS_CONFIRMADOS[ \t]*:[ \t]*(?:\r?\n[ \t]*)?([^\r\n]*)$")
_START_SECOND = re.compile(
    r"(?im)^\s*MOMENTO_INICIO_APROXIMADO\s*:\s*(INDETERMINADO|[0-9]+(?:[.,][0-9]+)?)\s*(?:s(?:egundos?)?)?\s*$"
)
_DETECTION_TYPES = {"GUN", "SMOKE", "FIRE", "FALL", "ASSAULT"}
_TYPE_ALIASES = {"PISTOLA": "GUN", "ARMA": "GUN", "WEAPON": "GUN", "GUN": "GUN",
                 "HUMO": "SMOKE", "SMOKE": "SMOKE", "FUEGO": "FIRE", "FIRE": "FIRE",
                 "CAIDA": "FALL", "CAÍDA": "FALL", "FALL": "FALL", "AGRESION": "ASSAULT",
                 "AGRESIÓN": "ASSAULT", "ASSAULT": "ASSAULT"}


def parse_verdict(text: str) -> str:
    values = _VERDICT.findall(text)
    return values[0].upper() if len(values) == 1 else "INDETERMINADO"


def parse_confirmed_detection_types(text: str) -> tuple[str, ...]:
    values = _CONFIRMED_TYPES.findall(text)
    if len(values) != 1:
        return ()
    if values[0].strip().upper() in {"NINGUNO", "NINGUNA", "NONE"}:
        return ()
    result = []
    for value in re.split(r"[,;|\s]+", values[0].upper()):
        detection_type = _TYPE_ALIASES.get(value)
        if detection_type in _DETECTION_TYPES and detection_type not in result:
            result.append(detection_type)
    return tuple(result)


def parse_start_second(text: str) -> float | None:
    values = _START_SECOND.findall(text)
    if len(values) != 1 or values[0].upper() == "INDETERMINADO":
        return None
    value = float(values[0].replace(",", "."))
    return value if math.isfinite(value) and value >= 0 else None


def summarize_candidates(results: tuple[ModelResult, ...]) -> tuple[list[dict], list[float]]:
    summaries = []
    moments = []
    for result in results:
        grouped = {}
        for observation in result.observations:
            if not math.isfinite(observation.second) or observation.second < 0:
                continue
            kind = observation.detection_type.upper()
            group = grouped.setdefault(kind, {"modelId": result.model_id, "detectionType": kind,
                "observations": 0, "firstSecond": observation.second, "lastSecond": observation.second,
                "maxConfidence": None, "peakSecond": None})
            group["observations"] += 1
            group["firstSecond"] = min(group["firstSecond"], observation.second)
            group["lastSecond"] = max(group["lastSecond"], observation.second)
            confidence = observation.confidence
            if (confidence is not None and math.isfinite(confidence) and 0 <= confidence <= 1
                    and (group["maxConfidence"] is None or confidence > group["maxConfidence"])):
                group["maxConfidence"] = confidence
                group["peakSecond"] = observation.second
        for group in grouped.values():
            moments.extend([group["firstSecond"], (group["firstSecond"] + group["lastSecond"]) / 2,
                            group["lastSecond"]])
            if group["peakSecond"] is not None:
                moments.append(group["peakSecond"])
            summaries.append(group)
        for signal in result.signals:
            if signal.alert_candidate:
                summaries.append({"modelId": result.model_id, "detectionType": signal.detection_type,
                                  "maxConfidence": signal.confidence})
    return summaries, moments


class QwenContextAnalyzer:
    model_id = "qwen3-vl-2b-instruct"

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir

    def analyze(self, video_path: Path, job: AnalysisJob) -> ModelResult:
        return self.analyze_with_candidates(video_path, job, ())

    def analyze_with_candidates(self, video_path: Path, job: AnalysisJob,
                                previous: tuple[ModelResult, ...]) -> ModelResult:
        summary, moments = summarize_candidates(previous)
        try:
            from Guardian_Qwen3_Analisis_Contexto import analizar_video
            result = analizar_video(video_path, self.model_dir,
                                   detector_context=summary, candidate_seconds=moments)
            payload = dict(result["payload"])
            text = payload.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Empty contextual report")
            verdict = parse_verdict(text)
            confirmed = parse_confirmed_detection_types(text)
            start_second = parse_start_second(text)
            if verdict == "POSIBLE_INCIDENTE" and start_second is None:
                verdict = "INDETERMINADO"
            payload.update({"verdict": verdict, "status": "AVAILABLE",
                            "confirmedDetectionTypes": list(confirmed),
                            "confirmedStartSecond": start_second})
            signals = tuple(Signal(kind, 1.0, self.model_id) for kind in confirmed) \
                if verdict == "POSIBLE_INCIDENTE" else ()
            return ModelResult(model_id=self.model_id,
                               context_document=ContextDocument(result["documentType"], payload),
                               metrics=result.get("metrics", {}), review_decision=verdict,
                               signals=signals)
        except Exception:
            return ModelResult(model_id=self.model_id,
                context_document=ContextDocument("qwen.context.es.v1",
                    {"text": "", "verdict": "INDETERMINADO", "status": "UNAVAILABLE",
                     "confirmedDetectionTypes": []}),
                review_decision="INDETERMINADO")
