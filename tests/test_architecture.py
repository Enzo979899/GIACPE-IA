from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from giacpe_ai.adapters.roboflow import RoboflowAnalyzer
from giacpe_ai.application import AnalysisCoordinator
from giacpe_ai.domain import AnalysisJob, ContextDocument, ModelResult, Signal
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
        result = run_payload({
            "jobId": str(uuid4()), "cameraId": str(uuid4()), "videoId": str(uuid4()),
            "videoDownloadUrl": "https://spring.example/video", "videoToken": "test",
        })
        self.assertEqual(result["status"], "ALERT_SENT")
        self.assertEqual([call.args[1] for call in gateway.update_job_status.call_args_list], [
            {"status": "RUNNING"}, {"status": "SUCCEEDED", "result": result},
        ])
