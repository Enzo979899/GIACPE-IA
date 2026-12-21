"""Contrato HTTP del trabajo enviado por Spring, sin GPU ni conexiones externas."""

import json
import threading
import tempfile
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from uuid import uuid4
from pathlib import Path

from giacpe_ai.http import AnalysisJobHandler, JobRunner
from giacpe_ai.outbox import PendingEventStore


class JobHttpTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict("os.environ", SPRING_BASE_URL="http://spring:8080", SPRING_CAMERA_TOKEN="test")
        env.start()
        self.addCleanup(env.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), AnalysisJobHandler)
        self.server.runner = JobRunner(PendingEventStore(Path(directory.name) / "pending.sqlite3"))
        self.addCleanup(self.server.server_close)
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.server.shutdown)
        job_id = str(uuid4())
        self.job = {
            "schemaVersion": "1", "jobId": job_id, "cameraId": str(uuid4()), "videoId": str(uuid4()),
            "videoToken": "test-token", "requestedModels": ["yolo11m", "roboflow", "qwen3-vl-2b-instruct"],
            "videoDownloadUrl": f"http://spring:8080/api/video-analysis/jobs/{job_id}/video",
        }

    def send(self, chunked=False):
        client = HTTPConnection(*self.server.server_address, timeout=3)
        self.addCleanup(client.close)
        body = json.dumps(self.job).encode()
        client.request("POST", "/api/analysis-jobs", iter([body]) if chunked else body,
                       {"Content-Type": "application/json"}, encode_chunked=chunked)
        with client.getresponse() as response:
            return response.status, json.load(response)

    def test_accepts_spring_envelope(self):
        received = threading.Event()
        with patch("giacpe_ai.http.run_payload", side_effect=lambda payload: received.set()) as worker:
            self.assertEqual(self.send(), (202, {"jobId": self.job["jobId"], "status": "ACCEPTED"}))
            self.assertTrue(received.wait(timeout=2))
            worker.assert_called_once_with(self.job)
            stored = self.server.runner.store.accepted_jobs()
            self.assertEqual(stored[0]["jobId"], self.job["jobId"])
            self.assertNotIn("videoToken", stored[0])

    def test_rejects_chunked_body_and_unrelated_url_before_dispatch(self):
        with patch("giacpe_ai.http.run_payload") as worker:
            self.assertEqual(self.send(chunked=True)[0], 411)
            self.job["videoDownloadUrl"] = "http://other/video"
            self.assertEqual(self.send()[0], 400)
            worker.assert_not_called()

    def test_persistence_failure_prevents_acceptance(self):
        with patch.object(self.server.runner.store, "remember_job", side_effect=OSError("disk")), \
             patch("giacpe_ai.http.run_payload") as worker:
            self.assertEqual(self.send()[0], 503)
            worker.assert_not_called()

    def test_duplicate_job_does_not_run_twice_and_changed_payload_is_rejected(self):
        entered, release = threading.Event(), threading.Event()
        def wait_for_release(payload):
            entered.set()
            release.wait(timeout=2)
        try:
            with patch("giacpe_ai.http.run_payload", side_effect=wait_for_release) as worker:
                self.assertEqual(self.send()[0], 202)
                self.assertTrue(entered.wait(timeout=2))
                self.assertEqual(self.send()[0], 202)
                self.job["videoId"] = str(uuid4())
                self.assertEqual(self.send()[0], 409)
                self.assertEqual(worker.call_count, 1)
        finally:
            release.set()
