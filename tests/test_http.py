"""Contrato HTTP del trabajo enviado por Spring, sin GPU ni conexiones externas."""

import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from uuid import uuid4

from giacpe_ai.http import AnalysisJobHandler


class JobHttpTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict("os.environ", SPRING_BASE_URL="http://spring:8080", SPRING_CAMERA_TOKEN="test")
        env.start()
        self.addCleanup(env.stop)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), AnalysisJobHandler)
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

    def test_rejects_chunked_body_and_unrelated_url_before_dispatch(self):
        with patch("giacpe_ai.http.run_payload") as worker:
            self.assertEqual(self.send(chunked=True)[0], 411)
            self.job["videoDownloadUrl"] = "http://other/video"
            self.assertEqual(self.send()[0], 400)
            worker.assert_not_called()
