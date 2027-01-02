"""Caso de uso principal: ejecutar modelos y notificar a Spring."""

from __future__ import annotations

import tempfile
import base64
import json
from heapq import merge
from itertools import groupby
from dataclasses import replace
from pathlib import Path
from typing import Iterable
from uuid import UUID, NAMESPACE_URL, uuid5

from .domain import AnalysisJob, ContextDocument, Evidence, ModelResult, Signal, new_event_id, now_utc
from .ports import Analyzer, SpringGateway
from .tracking import ObjectTracker, _iou
from .adapters.video_evidence import initial_capture


DETECTION_TYPES = {"GUN", "SMOKE", "FIRE", "FALL", "ASSAULT"}


class AnalysisCoordinator:
    """Orquesta modelos intercambiables sin conocer su implementación."""

    def __init__(self, analyzers: Iterable[Analyzer], spring: SpringGateway, outbox=None):
        self._analyzers = tuple(analyzers)
        self._spring = spring
        self._outbox = outbox
        self.delivery_queued = False
        self._visual_sequence = 0
        self._progress_sequence = 0
        self._visual_dimensions = None

    def process(self, job: AnalysisJob) -> dict:
        """Procesa un trabajo sin dejar vídeos ni resultados en el contenedor."""

        with tempfile.TemporaryDirectory(prefix=f"giacpe-{job.job_id}-") as temporary:
            video_path = Path(temporary) / f"{job.video_id}.mp4"
            self._spring.download_video(job, video_path)
            results = self._run_analyzers(video_path, job)
            qwen = next((item for item in results if item.model_id == "qwen3-vl-2b-instruct"), None)
            qwen = qwen or next((item for item in results if item.review_decision is not None), None)
            if qwen is not None:
                if qwen.review_decision == "INDETERMINADO":
                    return self._pending_review(job, results, video_path, force=True)
                if qwen.review_decision == "SIN_INDICIOS" and self._has_candidates(results):
                    return self._suppress_by_qwen(job, results, video_path)
                if qwen.review_decision == "POSIBLE_INCIDENTE":
                    context = qwen.context_document.payload \
                        if qwen.context_document is not None and isinstance(qwen.context_document.payload, dict) else {}
                    confirmed = tuple(context.get("confirmedDetectionTypes", ()))
                    start_second = context.get("confirmedStartSecond")
                    if not isinstance(start_second, (int, float)) or start_second < 0:
                        return self._pending_review(job, results, video_path, force=True)
                    if not confirmed:
                        candidate_types = {signal.detection_type.upper() for result in results
                                           for signal in result.signals if signal.alert_candidate
                                           and signal.detection_type.upper() in DETECTION_TYPES}
                        candidate_types.update(observation.detection_type.upper() for result in results
                                               for observation in result.observations
                                               if observation.detection_type.upper() in DETECTION_TYPES)
                        if len(candidate_types) == 1:
                            confirmed = tuple(candidate_types)
                        else:
                            return self._pending_review(job, results, video_path, force=True)
                    results = self._filter_detection_types(results, confirmed)
                    results = self._filter_observations_from_second(results, start_second)
                    if not any((result.observations or result.signals) for result in results if result.model_id != qwen.model_id):
                        return self._pending_review(job, results, video_path, force=True)
            tracking_results = [result for result in results if result.duration_seconds is not None]
            if tracking_results:
                return self._send_tracks(job, results, tracking_results, video_path)
        signals = self._detector_signals(results)
        if not signals:
            result = {
                "jobId": str(job.job_id),
                "status": "NO_ALERT_CANDIDATE",
                "alertDecision": "NO_DETECTOR_CANDIDATE",
                "models": [result.model_id for result in results],
                "contextDocuments": self._context_documents(results),
                "aiReport": self._ai_report(results),
            }
            items = [self._unassociated(job, item) for item in self._evidence(results)]
            result["unassociatedEvidenceCount"] = len(items)
            result["unassociatedEvidenceIds"] = [item["_unassociated"]["evidenceId"] for item in items]
            if self._outbox is not None and items:
                self._outbox.enqueue(job.job_id, job.camera_id, items, result)
                self.delivery_queued = True
            else:
                for item in items:
                    self._spring.upload_unassociated_evidence(item["_unassociated"])
            return result

        event_id = new_event_id()
        situation_id = job.situation_id or event_id
        primary = max(signals, key=lambda signal: signal.confidence)
        payload = self._event_payload(job, event_id, situation_id, primary, self._ai_report(results))
        evidence = self._evidence(results)
        result = {
            "jobId": str(job.job_id),
            "eventId": str(event_id),
            "situationId": str(situation_id),
            "status": "ALERT_SENT",
            "detectionType": primary.detection_type,
            "alertDecision": "ALERT_ALLOWED_BY_QWEN" if any(item.model_id == "qwen3-vl-2b-instruct"
                                                            and item.review_decision == "POSIBLE_INCIDENTE"
                                                            for item in results) else "DETECTOR_CANDIDATE",
            "models": [result.model_id for result in results],
            "contextDocuments": self._context_documents(results),
            "aiReport": self._ai_report(results),
        }
        if self._outbox is not None:
            captures = [i for i, item in enumerate(evidence) if item.kind == "INITIAL_CAPTURE"]
            used_indices = set()
            if len(captures) == 1:
                capture = evidence[captures[0]]
                if capture.media_type in {"image/jpeg", "image/png"} and 0 < len(capture.content) <= 2 * 1024 * 1024:
                    payload["initialCapture"] = {"mediaType": capture.media_type,
                        "contentBase64": base64.b64encode(capture.content).decode("ascii")}
                    used_indices.add(captures[0])
                else:
                    payload["initialCapture"] = {"failure": "GENERATION_FAILED"}
            operations = [payload]
            clips = [i for i, item in enumerate(evidence) if item.kind == "SELECTED_CLIP"]
            if len(clips) == 1 and evidence[clips[0]].media_type == "video/mp4" and 0 < len(evidence[clips[0]].content) <= 8 * 1024 * 1024:
                operations.append({"_evidence": {"eventId": str(event_id), "kind": "SELECTED_CLIP",
                    "mediaType": evidence[clips[0]].media_type,
                    "contentBase64": base64.b64encode(evidence[clips[0]].content).decode("ascii")}})
                used_indices.add(clips[0])
            unmatched = [item for i, item in enumerate(evidence) if i not in used_indices]
            retained = [self._unassociated(job, item) for item in unmatched]
            operations.extend(retained)
            result["unassociatedEvidenceCount"] = len(retained)
            result["unassociatedEvidenceIds"] = [item["_unassociated"]["evidenceId"] for item in retained]
            self._outbox.enqueue(job.job_id, job.camera_id, operations, result)
            self.delivery_queued = True
        else:
            self._spring.send_detection_event(payload)
            for item in evidence:
                self._spring.upload_evidence(event_id, item)
        return result

    def _pending_review(self, job: AnalysisJob, results: tuple[ModelResult, ...], video_path: Path,
                        force: bool = False):
        # Conservar candidatos y evidencias sin crear alertas confirmadas cuando
        # el evaluador no puede decidir. El vídeo sigue perteneciendo a Spring.
        candidates = []
        evidence = list(self._evidence(results))
        ai_report = self._ai_report(results)
        for model in results:
            for signal in model.signals:
                if signal.alert_candidate and signal.detection_type.upper() in DETECTION_TYPES:
                    candidates.append({"modelId": model.model_id, "detectionType": signal.detection_type.upper(),
                                       "confidence": signal.confidence})
            first_by_type = {}
            for observation in model.observations:
                kind = observation.detection_type.upper()
                if kind in DETECTION_TYPES and kind not in first_by_type:
                    first_by_type[kind] = observation
            for kind, observation in first_by_type.items():
                candidates.append({"modelId": model.model_id, "detectionType": kind,
                                   "firstSecond": observation.second, "confidence": observation.confidence})
                capture = initial_capture(video_path, observation.second)
                if "contentBase64" in capture:
                    evidence.append(Evidence(capture["mediaType"], base64.b64decode(capture["contentBase64"]),
                                             "INITIAL_CAPTURE", observation, model.model_id))
        if not candidates and not force:
            return None
        operations = [self._unassociated(job, item) for item in evidence]
        result = {"jobId": str(job.job_id), "status": "PENDING_HUMAN_REVIEW",
                  "alertDecision": "PENDING_HUMAN_REVIEW", "candidates": candidates,
                  "models": [item.model_id for item in results], "contextDocuments": self._context_documents(results),
                  "aiReport": self._ai_report(results),
                  "unassociatedEvidenceCount": len(operations),
                  "unassociatedEvidenceIds": [item["_unassociated"]["evidenceId"] for item in operations]}
        if self._outbox is not None and operations:
            self._outbox.enqueue(job.job_id, job.camera_id, operations, result)
            self.delivery_queued = True
        else:
            for item in operations:
                self._spring.upload_unassociated_evidence(item["_unassociated"])
        return result

    def _suppress_by_qwen(self, job: AnalysisJob, results: tuple[ModelResult, ...], video_path: Path):
        evidence = list(self._evidence(results))
        for model in results:
            for observation in model.observations:
                if observation.detection_type.upper() in DETECTION_TYPES:
                    capture = initial_capture(video_path, observation.second)
                    if "contentBase64" in capture:
                        evidence.append(Evidence(capture["mediaType"], base64.b64decode(capture["contentBase64"]),
                                                 "INITIAL_CAPTURE", observation, model.model_id))
                    break
        operations = [self._unassociated(job, item) for item in evidence]
        result = {"jobId": str(job.job_id), "status": "NO_ALERT_CANDIDATE",
                  "alertDecision": "SUPPRESSED_BY_QWEN", "models": [item.model_id for item in results],
                  "contextDocuments": self._context_documents(results),
                  "aiReport": self._ai_report(results),
                  "unassociatedEvidenceCount": len(operations),
                  "unassociatedEvidenceIds": [item["_unassociated"]["evidenceId"] for item in operations]}
        if self._outbox is not None and operations:
            self._outbox.enqueue(job.job_id, job.camera_id, operations, result)
            self.delivery_queued = True
        else:
            for item in operations:
                self._spring.upload_unassociated_evidence(item["_unassociated"])
        return result

    @staticmethod
    def _has_candidates(results: Iterable[ModelResult]) -> bool:
        return any(
            signal.alert_candidate and signal.detection_type.upper() in DETECTION_TYPES
            for result in results for signal in result.signals
        ) or any(
            observation.detection_type.upper() in DETECTION_TYPES
            for result in results for observation in result.observations
        )

    @staticmethod
    def _filter_detection_types(results: tuple[ModelResult, ...], allowed: tuple[str, ...]):
        if not allowed:
            return results
        accepted = {item.upper() for item in allowed}
        return tuple(replace(result,
            signals=tuple(signal for signal in result.signals if signal.detection_type.upper() in accepted),
            observations=tuple(item for item in result.observations if item.detection_type.upper() in accepted))
            for result in results)

    @staticmethod
    def _filter_observations_from_second(results: tuple[ModelResult, ...], start_second: float):
        return tuple(replace(result,
            observations=tuple(item for item in result.observations if item.second >= start_second))
            for result in results)

    @staticmethod
    def _ai_report(results: Iterable[ModelResult]) -> str | None:
        for result in results:
            if result.model_id != "qwen3-vl-2b-instruct" or result.context_document is None:
                continue
            payload = result.context_document.payload
            if isinstance(payload, dict) and isinstance(payload.get("text"), str) and payload["text"].strip():
                return payload["text"]
        return None

    def _send_tracks(self, job: AnalysisJob, results: tuple[ModelResult, ...], tracked: list[ModelResult],
                     video_path: Path | None = None) -> dict:
        if self._outbox is not None:
            with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", dir=self._outbox.path.parent) as spool:
                return self._collect_tracks(job, results, tracked, video_path, spool)
        return self._collect_tracks(job, results, tracked, video_path, None)

    def _collect_tracks(self, job: AnalysisJob, results: tuple[ModelResult, ...], tracked: list[ModelResult],
                        video_path: Path | None, spool) -> dict:
        # Los modelos analizan el mismo vídeo. Una misma caja observada por varios
        # modelos en el mismo instante se procesa una sola vez.
        def observations(result):
            return ((result.model_id, obs) for obs in result.observations)

        merged = merge(*(observations(result) for result in tracked),
                       key=lambda item: round(item[1].second, 3))
        tracker = ObjectTracker()
        sent = []
        payloads = []
        operation_count = 0
        evidence = list(self._evidence(results))
        ai_report = self._ai_report(results)
        used_evidence = set()
        eligible_evidence = set()

        def append_operation(payload):
            nonlocal operation_count
            operation_count += 1
            if spool is None:
                payloads.append(payload)
            else:
                spool.write(json.dumps(payload, ensure_ascii=False) + "\n")

        def send(events):
            for event in events:
                event_id = new_event_id()
                payload = {
                    "eventId": str(event_id), "situationId": str(event.situation_id),
                    "kind": event.kind, "sequence": event.sequence, "cameraId": str(job.camera_id),
                    "detectionType": event.detection_type, "detectedAt": now_utc(),
                }
                if event.end_reason is not None:
                    payload["endReason"] = event.end_reason
                if event.kind == "INICIO" and ai_report:
                    payload["aiReport"] = ai_report
                capture_kind = {"INICIO": "INITIAL_CAPTURE", "ACTUALIZACION": "UPDATE_CAPTURE"}.get(event.kind)
                field = {"INITIAL_CAPTURE": "initialCapture", "UPDATE_CAPTURE": "updateCapture"}.get(capture_kind)
                candidates = [i for i, item in enumerate(evidence)
                              if i in eligible_evidence and i not in used_evidence and item.kind == capture_kind
                              and item.observation is not None and event.observation is not None
                              and item.observation.detection_type == event.observation.detection_type
                              and round(item.observation.second, 3) == round(event.second, 3)
                              and _iou(item.observation.box, event.observation.box) >= 0.8]
                if len(candidates) == 1:
                    idx = candidates[0]
                    item = evidence[idx]
                    if item.media_type in {"image/jpeg", "image/png"} and 0 < len(item.content) <= 2 * 1024 * 1024:
                        payload[field] = {"mediaType": item.media_type,
                                          "contentBase64": base64.b64encode(item.content).decode("ascii")}
                        used_evidence.add(idx)
                    else:
                        payload[field] = {"failure": "GENERATION_FAILED"}
                elif event.kind == "INICIO" and video_path is not None:
                    payload["initialCapture"] = initial_capture(video_path, event.second)
                append_operation(payload)
                clips = [i for i, item in enumerate(evidence)
                         if i in eligible_evidence and i not in used_evidence and item.kind == "SELECTED_CLIP"
                         and item.observation is not None and event.observation is not None
                         and item.observation.detection_type == event.observation.detection_type
                         and round(item.observation.second, 3) == round(event.second, 3)
                         and _iou(item.observation.box, event.observation.box) >= 0.8]
                if event.kind != "FIN_SEGUIMIENTO" and len(clips) == 1:
                    index = clips[0]
                    clip = evidence[index]
                    if clip.media_type == "video/mp4" and 0 < len(clip.content) <= 8 * 1024 * 1024:
                        append_operation({"_evidence": {"eventId": str(event_id), "kind": clip.kind,
                            "mediaType": clip.media_type, "contentBase64": base64.b64encode(clip.content).decode("ascii")}})
                        used_evidence.add(index)
                # El instante relativo se conserva en el resultado del trabajo;
                # no se inventa una fecha de grabación que no conocemos.
                sent.append({**{key: value for key, value in payload.items() if key not in {"initialCapture", "updateCapture"}},
                             "videoSecond": event.second})

        last_frame = 0.0
        for second, frame in groupby(merged, key=lambda item: round(item[1].second, 3)):
            last_frame = second
            distinct = []
            for source, observation in frame:
                if not any(s != source and o.detection_type == observation.detection_type
                           and _iou(o.box, observation.box) >= 0.8 for s, o in distinct):
                    distinct.append((source, observation))
            # Una evidencia en un fotograma intermedio necesita un evento de
            # actualización propio, aunque no hayan transcurrido cinco segundos.
            observations = [replace(o, second=second) for _, o in distinct]
            forced = set()
            eligible_evidence = set()
            for evidence_index, item in enumerate(evidence):
                if item.observation is None:
                    continue
                if round(item.observation.second, 3) != second:
                    continue
                matches = [i for i, observation in enumerate(observations)
                           if observation.detection_type == item.observation.detection_type
                           and _iou(observation.box, item.observation.box) >= 0.8]
                if len(matches) == 1:
                    eligible_evidence.add(evidence_index)
                    if item.kind in {"UPDATE_CAPTURE", "SELECTED_CLIP"}:
                        forced.add(matches[0])
            send(tracker.advance(second, observations, frozenset(forced)))
        end = max((result.duration_seconds or 0 for result in tracked), default=0)
        end = max(end, last_frame)
        send(tracker.finish(end))
        retained = []
        for index, item in enumerate(evidence):
            if index not in used_evidence:
                operation = self._unassociated(job, item)
                retained.append(operation["_unassociated"]["evidenceId"])
                append_operation(operation)
        starts = [event for event in sent if event["kind"] == "INICIO"]
        result = {
            "jobId": str(job.job_id), "status": "ALERT_SENT" if starts else "NO_ALERT_CANDIDATE",
            "alertDecision": "ALERT_ALLOWED_BY_QWEN" if starts else "NO_DETECTOR_CANDIDATE",
            "events": sent, "models": [result.model_id for result in results],
            "contextDocuments": self._context_documents(results),
            "aiReport": ai_report,
            "unassociatedEvidenceCount": len(retained), "unassociatedEvidenceIds": retained,
        }
        if self._outbox is not None and operation_count:
            spool.seek(0)
            self._outbox.enqueue(job.job_id, job.camera_id, (json.loads(line) for line in spool), result)
            self.delivery_queued = True
        else:
            for payload in payloads:
                if "_unassociated" in payload:
                    self._spring.upload_unassociated_evidence(payload["_unassociated"])
                elif "_evidence" in payload:
                    item = payload["_evidence"]
                    self._spring.upload_evidence(UUID(item["eventId"]), Evidence(
                        item["mediaType"], base64.b64decode(item["contentBase64"]), item["kind"]))
                else:
                    self._spring.send_detection_event(payload)
        return result

    @staticmethod
    def _unassociated(job: AnalysisJob, item: Evidence) -> dict:
        observation = None if item.observation is None else {
            "detectionType": item.observation.detection_type, "second": item.observation.second,
            "box": list(item.observation.box), "confidence": item.observation.confidence,
        }
        return {"_unassociated": {"jobId": str(job.job_id), "evidenceId": str(new_event_id()),
            "kind": item.kind, "mediaType": item.media_type, "source": item.source, "observation": observation,
            "contentBase64": base64.b64encode(item.content).decode("ascii")}}

    def _send_visual_detections(self, job: AnalysisJob, video_path: Path,
                                results: tuple[ModelResult, ...]) -> None:
        if not any(result.observations for result in results):
            return
        sender = getattr(self._spring, "send_visual_detections", None)
        if sender is None:
            return
        if self._visual_dimensions is None:
            import cv2
            capture = cv2.VideoCapture(str(video_path))
            try:
                width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                if not capture.isOpened() or width <= 0 or height <= 0:
                    raise ValueError("Cannot determine video dimensions")
                self._visual_dimensions = (width, height)
            finally:
                capture.release()
        width, height = self._visual_dimensions
        batch = []
        for result in results:
            for observation in result.observations:
                x1, y1, x2, y2 = observation.box
                box = [max(0.0, min(1.0, value / dimension)) for value, dimension in
                       zip((x1, y1, x2, y2), (width, height, width, height))]
                if box[0] >= box[2] or box[1] >= box[3]:
                    continue
                identity = f"{job.job_id}:{result.model_id}:{observation.frame}:{observation.second:.6f}:{observation.detection_type}:{observation.box}"
                batch.append({"id": str(uuid5(NAMESPACE_URL, identity)), "frame": observation.frame,
                              "second": observation.second, "type": observation.detection_type,
                              "model": result.model_id, "confidence": observation.confidence, "box": box})
                if len(batch) == 200:
                    sender(job, self._visual_sequence, batch)
                    self._visual_sequence += 1
                    batch = []
        if batch:
            sender(job, self._visual_sequence, batch)
            self._visual_sequence += 1

    def _send_progress(self, job: AnalysisJob, model: str, phase: str, second: float) -> None:
        sender = getattr(self._spring, "send_progress", None)
        if sender is not None:
            sender(job, self._progress_sequence, model, phase, second)
            self._progress_sequence += 1

    def _run_analyzers(self, video_path: Path, job: AnalysisJob) -> tuple[ModelResult, ...]:
        self._visual_sequence = 0
        self._progress_sequence = 0
        self._visual_dimensions = None
        requested = set(job.requested_models)
        selected = (
            analyzer
            for analyzer in self._analyzers
            if not requested or analyzer.model_id in requested
        )
        selected = tuple(selected)
        ordinary = [analyzer for analyzer in selected if not callable(getattr(type(analyzer), "analyze_with_candidates", None))]
        advisers = [analyzer for analyzer in selected if callable(getattr(type(analyzer), "analyze_with_candidates", None))]
        results = []
        for analyzer in ordinary:
            model_id = analyzer.model_id
            self._send_progress(job, model_id, "STARTED", 0)
            pending = []
            last_reported = 0.0
            covered = 0.0

            def on_frame(second, observations):
                nonlocal last_reported, covered, pending
                covered = max(covered, second)
                pending.extend(observations)
                if len(pending) >= 200 or second - last_reported >= 5:
                    if pending:
                        self._send_visual_detections(job, video_path,
                                                     (ModelResult(model_id, observations=tuple(pending)),))
                        pending = []
                    self._send_progress(job, model_id, "RUNNING", covered)
                    last_reported = second

            progressive = (getattr(analyzer, "analyze_with_progress", None)
                           if callable(getattr(type(analyzer), "analyze_with_progress", None))
                           and "analyze" not in vars(analyzer) else None)
            if progressive is not None:
                result = progressive(video_path, job, on_frame)
                if pending:
                    self._send_visual_detections(job, video_path,
                                                 (ModelResult(model_id, observations=tuple(pending)),))
            else:
                result = analyzer.analyze(video_path, job)
                self._send_visual_detections(job, video_path, (result,))
            results.append(result)
            self._send_progress(job, model_id, "COMPLETED", result.duration_seconds or covered)
        for adviser in advisers:
            self._send_progress(job, adviser.model_id, "CONTEXT", 0)
            results.append(adviser.analyze_with_candidates(video_path, job, tuple(results)))
            self._send_progress(job, adviser.model_id, "COMPLETED", 0)
        # Spring solicita este evaluador para los vídeos. Si no está configurado,
        # su ausencia tampoco debe convertirse en una confirmación automática.
        qwen_id = "qwen3-vl-2b-instruct"
        if qwen_id in requested and not any(item.model_id == qwen_id for item in results):
            results.append(ModelResult(qwen_id,
                context_document=ContextDocument("qwen.context.es.v1",
                    {"text": "", "verdict": "INDETERMINADO", "status": "UNAVAILABLE"}),
                review_decision="INDETERMINADO"))
        return tuple(results)

    @staticmethod
    def _detector_signals(results: Iterable[ModelResult]) -> tuple[Signal, ...]:
        return tuple(
            signal
            for result in results
            for signal in result.signals
            if signal.alert_candidate and signal.detection_type.upper() in DETECTION_TYPES
        )

    @staticmethod
    def _evidence(results: Iterable[ModelResult]) -> tuple[Evidence, ...]:
        return tuple(replace(item, source=item.source or result.model_id)
                     for result in results for item in result.evidence)

    @staticmethod
    def _context_documents(results: Iterable[ModelResult]) -> list[dict]:
        return [
            {"documentType": result.context_document.document_type, "payload": result.context_document.payload}
            for result in results
            if result.context_document is not None
        ]

    @staticmethod
    def _event_payload(
        job: AnalysisJob, event_id: UUID, situation_id: UUID, signal: Signal, ai_report: str | None
    ) -> dict:
        # La prioridad no se envía: Spring la calcula con su propia política.
        payload = {
            "jobId": str(job.job_id),
            "eventId": str(event_id),
            "situationId": str(situation_id),
            "kind": "INICIO",
            "sequence": 1,
            "cameraId": str(job.camera_id),
            "detectionType": signal.detection_type.upper(),
            "detectedAt": now_utc(),
        }
        if ai_report:
            payload["aiReport"] = ai_report
        return payload


class RecordingSpringGateway:
    """Gateway útil para pruebas locales; no persiste vídeos ni resultados."""

    def __init__(self):
        self.events: list[dict] = []
        self.evidence: list[tuple[UUID, Evidence]] = []
        self.unassociated: list[dict] = []

    def download_video(self, job: AnalysisJob, destination: Path) -> None:
        raise RuntimeError("RecordingSpringGateway no descarga vídeos; úsalo con process_path en pruebas")

    def send_detection_event(self, payload: dict) -> None:
        self.events.append(payload)

    def upload_evidence(self, event_id: UUID, evidence: Evidence) -> None:
        self.evidence.append((event_id, evidence))

    def upload_unassociated_evidence(self, item: dict) -> None:
        self.unassociated.append(item)
