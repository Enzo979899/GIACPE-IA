from __future__ import annotations

import unittest
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from giacpe_ai.adapters.roboflow import RoboflowAnalyzer
from giacpe_ai.application import AnalysisCoordinator
from giacpe_ai.domain import AnalysisJob, ContextDocument, ModelResult, Signal
from giacpe_ai.tracking import Observation
from giacpe_ai.worker import configured_analyzers, run_payload


class FakeGateway:
    def __init__(self):
        self.events = []
        self.evidence = []
        self.downloaded_path = None

    def download_video(self, job, destination: Path):
        self.downloaded_path = destination
        destination.write_bytes(b"video supplied by spring")

    def send_detection_event(self, payload):
        self.events.append(payload)

    def upload_evidence(self, event_id, evidence):
        self.evidence.append((event_id, evidence))


class FakeAnalyzer:
    def __init__(self, model_id, result):
        self.model_id = model_id
        self.result = result

    def analyze(self, video_path, job):
        assert video_path.exists()
        return self.result


def make_job():
    return AnalysisJob(
        job_id=uuid4(), camera_id=uuid4(), video_id=uuid4(),
        video_download_url="https://spring.example/video",
    )


class ArchitectureTests(unittest.TestCase):
    def test_qwen_suppresses_detector_candidates_and_keeps_evidence(self):
        gateway = FakeGateway()
        gateway.upload_unassociated_evidence = Mock()
        detector = ModelResult("detector", observations=(Observation("GUN", 2.0, (1, 2, 3, 4), 0.8),),
                               duration_seconds=10.0)
        context = ModelResult("qwen3-vl-2b-instruct", review_decision="SIN_INDICIOS",
            context_document=ContextDocument("qwen.context.es.v1", {"status": "AVAILABLE", "verdict": "SIN_INDICIOS", "text": "No se observa arma."}))
        coordinator = AnalysisCoordinator([FakeAnalyzer("detector", detector), FakeAnalyzer("qwen3-vl-2b-instruct", context)], gateway)
        with patch("giacpe_ai.application.initial_capture", return_value={"mediaType": "image/jpeg", "contentBase64": "anBn"}):
            result = coordinator.process(make_job())
        self.assertEqual(result["alertDecision"], "SUPPRESSED_BY_QWEN")
        self.assertEqual(gateway.events, [])
        self.assertGreaterEqual(gateway.upload_unassociated_evidence.call_count, 1)

    def test_qwen_confirmed_type_is_the_only_type_tracked(self):
        gateway = FakeGateway()
        gun = ModelResult("detector", observations=(Observation("GUN", 0, (0, 0, 10, 10)),), duration_seconds=1)
        fall = ModelResult("detector2", observations=(Observation("FALL", 0, (20, 0, 30, 10)),), duration_seconds=1)
        qwen = ModelResult("qwen3-vl-2b-instruct", review_decision="POSIBLE_INCIDENTE",
            signals=(Signal("GUN", 1.0, "qwen"),),
            context_document=ContextDocument("qwen.context.es.v1", {"confirmedDetectionTypes": ["GUN"],
                "confirmedStartSecond": 0, "text": "x", "verdict": "POSIBLE_INCIDENTE"}))
        result = AnalysisCoordinator([FakeAnalyzer("detector", gun), FakeAnalyzer("detector2", fall), FakeAnalyzer("qwen3-vl-2b-instruct", qwen)], gateway).process(make_job())
        self.assertEqual({event["detectionType"] for event in result["events"]}, {"GUN"})

    def test_qwen_possible_incident_allows_single_detector_type(self):
        gateway = FakeGateway()
        detector = ModelResult("detector", signals=(Signal("GUN", 0.8, "detector"),))
        qwen = ModelResult("qwen3-vl-2b-instruct", review_decision="POSIBLE_INCIDENTE",
            context_document=ContextDocument("qwen.context.es.v1", {"text": "Posible arma",
                "confirmedStartSecond": 0, "verdict": "POSIBLE_INCIDENTE"}))
        result = AnalysisCoordinator([FakeAnalyzer("detector", detector), FakeAnalyzer("qwen3-vl-2b-instruct", qwen)], gateway).process(make_job())
        self.assertEqual(result["status"], "ALERT_SENT")
        self.assertEqual(result["alertDecision"], "ALERT_ALLOWED_BY_QWEN")
        self.assertEqual(gateway.events[0]["detectionType"], "GUN")

    def test_qwen_report_is_attached_to_the_start_event(self):
        gateway = FakeGateway()
        detector = ModelResult("detector", signals=(Signal("GUN", 0.8, "detector"),))
        qwen = ModelResult("qwen3-vl-2b-instruct", review_decision="POSIBLE_INCIDENTE",
            context_document=ContextDocument("qwen.context.es.v1", {"text": "Informe automático de Qwen",
                "confirmedStartSecond": 0}))
        AnalysisCoordinator([FakeAnalyzer("detector", detector), FakeAnalyzer("qwen3-vl-2b-instruct", qwen)], gateway).process(make_job())
        self.assertEqual(gateway.events[0]["aiReport"], "Informe automático de Qwen")

    def test_requested_but_unconfigured_qwen_is_unavailable(self):
        job = replace(make_job(), requested_models=("detector", "qwen3-vl-2b-instruct"))
        detector = ModelResult("detector", signals=(Signal("GUN", 0.9, "detector"),))
        gateway = FakeGateway()
        result = AnalysisCoordinator([FakeAnalyzer("detector", detector)], gateway).process(job)
        self.assertEqual(result["status"], "PENDING_HUMAN_REVIEW")
        self.assertEqual(result["contextDocuments"][0]["payload"]["status"], "UNAVAILABLE")
        self.assertEqual(gateway.events, [])

    def test_indeterminate_review_preserves_candidate_without_alert(self):
        gateway = FakeGateway()
        gateway.upload_unassociated_evidence = Mock()
        detector = ModelResult("detector", observations=(Observation("GUN", 2.0, (1, 2, 3, 4), 0.8),),
                               duration_seconds=10.0)
        context = ModelResult("qwen", context_document=ContextDocument("qwen.context.es.v1",
            {"status": "UNAVAILABLE", "verdict": "INDETERMINADO"}), review_decision="INDETERMINADO")
        coordinator = AnalysisCoordinator([FakeAnalyzer("detector", detector), FakeAnalyzer("qwen", context)], gateway)
        with patch("giacpe_ai.application.initial_capture", return_value={"mediaType": "image/jpeg", "contentBase64": "anBn"}):
            result = coordinator.process(make_job())
        self.assertEqual(result["status"], "PENDING_HUMAN_REVIEW")
        self.assertEqual(result["candidates"][0]["detectionType"], "GUN")
        self.assertEqual(result["unassociatedEvidenceCount"], 1)
        self.assertEqual(gateway.events, [])
        self.assertEqual(gateway.upload_unassociated_evidence.call_count, 1)

    def test_incomplete_roboflow_analysis_is_not_a_negative_detection(self):
        detector = Mock()
        detector.analizar_video.return_value = {"complete": False, "error": "inference unavailable"}
        gateway = FakeGateway()
        with patch.dict("sys.modules", {"Guardian_Roboflow_Video": detector}):
            with self.assertRaisesRegex(RuntimeError, "inference unavailable"):
                AnalysisCoordinator([RoboflowAnalyzer()], gateway).process(make_job())
        self.assertEqual(gateway.events, [])
        self.assertFalse(gateway.downloaded_path.exists())

    def test_context_alone_does_not_create_alert(self):
        gateway = FakeGateway()
        coordinator = AnalysisCoordinator(
            [FakeAnalyzer("qwen", ModelResult(
                model_id="qwen",
                context_document=ContextDocument("context.v1", {"text": "situación normal"}),
            ))], gateway
        )

        result = coordinator.process(make_job())

        self.assertEqual(result["status"], "NO_ALERT_CANDIDATE")
        self.assertEqual(gateway.events, [])


    def test_detector_sends_type_without_priority_and_keeps_video_temporary(self):
        gateway = FakeGateway()
        coordinator = AnalysisCoordinator(
            [FakeAnalyzer("detector-a", ModelResult(
                model_id="detector-a",
                signals=(Signal("GUN", 0.91, "detector-a"),),
            ))], gateway
        )

        result = coordinator.process(make_job())

        self.assertEqual(result["status"], "ALERT_SENT")
        self.assertEqual(gateway.events[0]["detectionType"], "GUN")
        self.assertIs(type(gateway.events[0]["sequence"]), int)
        self.assertEqual(gateway.events[0]["sequence"], 1)
        self.assertNotIn("priority", gateway.events[0])
        self.assertIsNotNone(gateway.downloaded_path)
        self.assertEqual(gateway.downloaded_path.suffix, ".mp4")
        self.assertFalse(gateway.downloaded_path.exists())

    @patch.dict("os.environ", GIACPE_ANALYZERS="yolo11m,roboflow,qwen")
    def test_spring_requested_models_include_qwen_context(self):
        requested = ("yolo11m", "roboflow", "qwen3-vl-2b-instruct")
        analyzers = configured_analyzers()
        for analyzer in analyzers:
            analyzer.analyze = Mock(return_value=ModelResult(model_id=analyzer.model_id))
            if hasattr(analyzer, "analyze_with_candidates"):
                analyzer.analyze_with_candidates = Mock(return_value=ModelResult(model_id=analyzer.model_id))
        job = replace(make_job(), requested_models=requested)
        result = AnalysisCoordinator(analyzers, FakeGateway()).process(job)
        self.assertEqual(result["models"], list(requested))

    @patch("giacpe_ai.worker.configured_analyzers")
    @patch("giacpe_ai.worker.SpringHttpGateway.from_env")
    def test_worker_reports_progress_and_structured_result(self, from_env, configured):
        gateway = FakeGateway()
        gateway.update_job_status = Mock()
        from_env.return_value = gateway
        configured.return_value = [FakeAnalyzer("roboflow", ModelResult(
            model_id="roboflow", signals=(Signal("GUN", 0.9, "roboflow"),),
        ))]
        gateway.complete_delivery = Mock()
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict("os.environ", {"GIACPE_PENDING_DB": str(Path(directory) / "pending.sqlite3")}):
                result = run_payload({
                    "jobId": str(uuid4()), "cameraId": str(uuid4()), "videoId": str(uuid4()),
                    "videoDownloadUrl": "https://spring.example/video", "videoToken": "test",
                })
        self.assertEqual(result["status"], "ALERT_SENT")
        self.assertEqual([call.args[1] for call in gateway.update_job_status.call_args_list], [
            {"status": "RUNNING"},
        ])
        gateway.complete_delivery.assert_called_once()
