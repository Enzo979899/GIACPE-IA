from __future__ import annotations

import unittest
from pathlib import Path
from uuid import uuid4

from giacpe_ai.application import AnalysisCoordinator
from giacpe_ai.domain import AnalysisJob, ContextDocument, ModelResult, Signal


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
        self.assertNotIn("priority", gateway.events[0])
        self.assertIsNotNone(gateway.downloaded_path)
        self.assertFalse(gateway.downloaded_path.exists())
