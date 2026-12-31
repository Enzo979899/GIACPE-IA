import json
import sqlite3
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch
from uuid import uuid4

from giacpe_ai.outbox import PendingEventStore
from giacpe_ai.domain import ModelResult, Signal
from giacpe_ai.worker import run_payload
from giacpe_ai.infrastructure import SpringHttpGateway, SpringRequestError
from giacpe_ai.application import AnalysisCoordinator
from giacpe_ai.domain import AnalysisJob
from giacpe_ai.tracking import Observation
from giacpe_ai.http import JobRunner


class PendingEventStoreTests(unittest.TestCase):
    def test_submit_keeps_token_in_memory_and_duplicate_uses_persistent_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.db"
            store = PendingEventStore(path)
            payload = {"jobId": str(uuid4()), "cameraId": str(uuid4()),
                       "videoId": str(uuid4()), "videoToken": "original-secret"}
            runner = JobRunner(store)
            actions = []
            with patch.object(runner, "_start", side_effect=lambda job, action: actions.append(action)), \
                 patch("giacpe_ai.http.run_payload") as worker:
                runner.submit(payload)
                self.assertNotIn(b"original-secret", path.read_bytes())
                actions[0]()
                worker.assert_called_once_with(payload)
                self.assertEqual(worker.call_args.args[0]["videoToken"], "original-secret")
            store.remember_job({**payload, "videoToken": "rotated-secret"})
            self.assertEqual(len(store.accepted_jobs()), 1)
            self.assertNotIn(b"rotated-secret", path.read_bytes())
            with self.assertRaises(ValueError):
                store.remember_job({**payload, "videoId": str(uuid4())})

    def test_legacy_rows_are_sanitized_without_losing_batches_or_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.db"
            store = PendingEventStore(path)
            camera, queued, accepted = uuid4(), uuid4(), uuid4()
            envelopes = [{"jobId": str(job), "cameraId": str(camera),
                          "videoToken": "legacy-secret", "videoId": str(uuid4())}
                         for job in (queued, accepted)]
            with sqlite3.connect(path) as db:
                db.executemany("INSERT INTO accepted_jobs VALUES(?,?,?)",
                               [(p["jobId"], p["cameraId"], json.dumps(p)) for p in envelopes])
            event = {"eventId": str(uuid4())}
            store.enqueue(queued, camera, [event], {"status": "ALERT_SENT"})
            recovered = PendingEventStore(path)
            self.assertNotIn(b"legacy-secret", path.read_bytes())
            self.assertEqual(recovered.accepted_jobs(),
                             [{k: v for k, v in p.items() if k != "videoToken"} for p in envelopes])
            recovered.remember_job({**envelopes[0], "videoToken": "rotated-secret"})
            gateway = Mock()
            recovered.deliver(queued, gateway)
            gateway.send_detection_event.assert_called_once_with(event)
            gateway.complete_delivery.assert_called_once_with(queued, {"status": "ALERT_SENT"})
            self.assertEqual([p["jobId"] for p in recovered.accepted_jobs()], [str(accepted)])
            runner = JobRunner(recovered)
            gateway.recover_job.return_value = {"status": "READY", "videoToken": "fresh-secret"}
            with patch.object(runner, "_start", side_effect=lambda job, action: action()), \
                 patch("giacpe_ai.http.SpringHttpGateway.from_env", return_value=gateway), \
                 patch("giacpe_ai.http.run_payload") as worker:
                runner.recover_once()
                worker.assert_called_once_with({**envelopes[1], "videoToken": "fresh-secret"})
            for secret in (b"legacy-secret", b"rotated-secret", b"fresh-secret"):
                self.assertNotIn(secret, path.read_bytes())

    def test_transient_recovery_is_retained_and_terminal_is_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PendingEventStore(Path(directory) / "state.db")
            payload = {"jobId": str(uuid4()), "cameraId": str(uuid4()), "videoToken": "secret"}
            store.remember_job(payload)
            runner = JobRunner(store)
            gateway = Mock()
            gateway.recover_job.side_effect = SpringRequestError("unavailable", retryable=True)
            with patch.object(runner, "_start", side_effect=lambda job, action: action()), \
                 patch("giacpe_ai.http.SpringHttpGateway.from_env", return_value=gateway), \
                 patch("giacpe_ai.http.run_payload") as worker:
                with self.assertRaises(SpringRequestError):
                    runner.recover_once()
                self.assertEqual(len(store.accepted_jobs()), 1)
                gateway.recover_job.side_effect = None
                gateway.recover_job.return_value = {"status": "TERMINAL"}
                runner.recover_once()
                self.assertEqual(store.accepted_jobs(), [])
                worker.assert_not_called()

    def test_runner_replays_batches_with_camera_credentials_without_models(self):
        for accepted_envelope in (False, True):
            with self.subTest(accepted_envelope=accepted_envelope), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "state.db"
                job, camera = uuid4(), uuid4()
                store = PendingEventStore(path)
                if accepted_envelope:
                    store.remember_job({"jobId": str(job), "cameraId": str(camera), "videoToken": "secret"})
                event = {"eventId": str(uuid4())}
                store.enqueue(job, camera, [event], {"status": "ALERT_SENT"})
                runner = JobRunner(PendingEventStore(path))
                env = {"SPRING_BASE_URL": "https://spring", "SPRING_CAMERA_TOKEN": "wrong-camera",
                       "SPRING_CAMERA_TOKENS_JSON": json.dumps({str(camera): "camera-secret"})}
                with patch.dict("os.environ", env, clear=True), \
                     patch.object(runner, "_start", side_effect=lambda job, action: action()), \
                     patch.object(SpringHttpGateway, "_open") as request, \
                     patch("giacpe_ai.http.run_payload") as worker:
                    request.side_effect = [TimeoutError("lost response"), Mock(), Mock()]
                    with self.assertRaises(TimeoutError):
                        runner.recover_once()
                    runner.recover_once()
                    worker.assert_not_called()
                    requests = [c.args[0] for c in request.call_args_list]
                    self.assertEqual(requests[0].data, requests[1].data)
                    self.assertEqual(json.loads(requests[1].data), event)
                    self.assertTrue(requests[2].full_url.endswith(f"/{job}/completion"))
                    self.assertTrue(all(r.get_header("Authorization") == "Bearer camera-secret" for r in requests))
                    self.assertFalse(store.pending())
                    self.assertFalse(store.accepted_jobs())

    def test_restart_replays_same_ids_and_finishes_after_acknowledgement(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pending.sqlite3"
            job, camera = uuid4(), uuid4()
            events = [{"eventId": str(uuid4()), "sequence": 1},
                      {"eventId": str(uuid4()), "sequence": 2}]
            result = {"status": "ALERT_SENT"}
            store = PendingEventStore(path)
            store.enqueue(job, camera, events, result)
            failing = Mock()
            failing.send_detection_event.side_effect = [None, RuntimeError("network")]
            with self.assertRaises(RuntimeError):
                store.deliver(job, failing)
            self.assertEqual(store.pending(), [(job, camera)])
            recovered = PendingEventStore(path)
            gateway = Mock()
            self.assertTrue(recovered.deliver(job, gateway))
            gateway.send_detection_event.assert_called_once_with(events[1])
            gateway.complete_delivery.assert_called_once_with(job, result)
            self.assertEqual(recovered.pending(), [])

    def test_lost_ack_replays_identical_payload_and_completion_failure_is_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PendingEventStore(Path(directory) / "state.db")
            job, camera = uuid4(), uuid4()
            event = {"eventId": str(uuid4()), "initialCapture": {"contentBase64": "YWJj"}}
            store.enqueue(job, camera, [event], {"status": "ALERT_SENT"})
            gateway = Mock()
            gateway.send_detection_event.side_effect = [TimeoutError("response lost"), None]
            with self.assertRaises(TimeoutError):
                store.deliver(job, gateway)
            gateway.complete_delivery.side_effect = [RuntimeError("completion failed"), None]
            with self.assertRaises(RuntimeError):
                store.deliver(job, gateway)
            store.deliver(job, gateway)
            self.assertEqual(gateway.send_detection_event.call_count, 2)
            self.assertEqual(gateway.send_detection_event.call_args_list[0].args[0], event)
            self.assertEqual(gateway.send_detection_event.call_args_list[1].args[0], event)
            self.assertEqual(gateway.complete_delivery.call_count, 2)
            self.assertFalse(store.has_job(job))

    def test_batch_is_atomic_on_serialization_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PendingEventStore(Path(directory) / "state.db")
            with self.assertRaises(TypeError):
                store.enqueue(uuid4(), uuid4(), [{"notJson": object()}], {})
            self.assertEqual(store.pending(), [])

    def test_only_one_worker_can_own_the_same_persistent_queue(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.db"
            first, second = PendingEventStore(path), PendingEventStore(path)
            with first.worker_lock():
                with self.assertRaises(OSError):
                    with second.worker_lock():
                        self.fail("second worker unexpectedly acquired lock")
            with second.worker_lock():
                pass

    def test_restart_recovers_accepted_job_with_fresh_token(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.db"
            job, camera = uuid4(), uuid4()
            payload = {"jobId": str(job), "cameraId": str(camera), "videoId": str(uuid4()),
                       "videoDownloadUrl": "https://spring/video", "videoToken": "old-secret"}
            PendingEventStore(path).remember_job(payload)
            self.assertNotIn(b"old-secret", path.read_bytes())
            recovered = PendingEventStore(path)
            gateway = Mock()
            gateway.recover_job.return_value = {"status": "READY", "videoToken": "new-secret"}
            completed = threading.Event()
            with patch("giacpe_ai.http.SpringHttpGateway.from_env", return_value=gateway) as credentials, \
                 patch("giacpe_ai.http.run_payload", side_effect=lambda p: (recovered.remember_job(p), completed.set())) as worker:
                JobRunner(recovered).recover_once()
                self.assertTrue(completed.wait(2))
                self.assertEqual(worker.call_args.args[0]["videoToken"], "new-secret")
                gateway.recover_job.assert_called_once_with(job)
                credentials.assert_called_once_with(camera)
                self.assertNotIn(b"old-secret", path.read_bytes())
                self.assertNotIn(b"new-secret", path.read_bytes())
                self.assertNotIn("videoToken", recovered.accepted_jobs()[0])

    def test_clip_is_retried_after_its_event_without_resending_acknowledged_event(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PendingEventStore(Path(directory) / "state.db")
            job, camera, event_id = uuid4(), uuid4(), uuid4()
            event = {"eventId": str(event_id)}
            clip = {"_evidence": {"eventId": str(event_id), "kind": "SELECTED_CLIP",
                                   "mediaType": "video/mp4", "contentBase64": "Y2xpcA=="}}
            store.enqueue(job, camera, [event, clip], {"status": "ALERT_SENT"})
            gateway = Mock()
            gateway.upload_evidence.side_effect = [RuntimeError("network"), None]
            with self.assertRaises(RuntimeError):
                store.deliver(job, gateway)
            PendingEventStore(Path(directory) / "state.db").deliver(job, gateway)
            gateway.send_detection_event.assert_called_once_with(event)
            self.assertEqual(gateway.upload_evidence.call_count, 2)
            self.assertEqual(gateway.upload_evidence.call_args.args[1].content, b"clip")
            gateway.complete_delivery.assert_called_once()

    def test_unassociated_evidence_is_durable_and_delivered_before_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.db"
            store = PendingEventStore(path)
            job, camera = uuid4(), uuid4()
            item = {"jobId": str(job), "evidenceId": str(uuid4()), "kind": "INITIAL_CAPTURE",
                    "mediaType": "image/jpeg", "observation": None, "contentBase64": "aW1hZ2U="}
            store.enqueue(job, camera, [{"_unassociated": item}], {"status": "NO_ALERT_CANDIDATE"})
            gateway = Mock()
            gateway.upload_unassociated_evidence.side_effect = [RuntimeError("network"), None]
            with self.assertRaises(RuntimeError):
                store.deliver(job, gateway)
            gateway.complete_delivery.assert_not_called()
            PendingEventStore(path).deliver(job, gateway)
            self.assertEqual(gateway.upload_unassociated_evidence.call_count, 2)
            gateway.upload_unassociated_evidence.assert_called_with(item)
            gateway.complete_delivery.assert_called_once()

    def test_no_alert_with_unassociated_evidence_uses_durable_queue(self):
        from giacpe_ai.domain import Evidence
        with tempfile.TemporaryDirectory() as directory:
            store = PendingEventStore(Path(directory) / "state.db")
            job = AnalysisJob(uuid4(), uuid4(), uuid4(), "https://spring/video")
            analyzer = Mock(model_id="detector")
            analyzer.analyze.return_value = ModelResult("detector", evidence=(Evidence("image/jpeg", b"image"),))
            gateway = Mock()
            gateway.download_video.side_effect = lambda job, dest: dest.write_bytes(b"video")
            coordinator = AnalysisCoordinator([analyzer], gateway, store)
            result = coordinator.process(job)
            self.assertTrue(coordinator.delivery_queued)
            self.assertEqual(result["status"], "NO_ALERT_CANDIDATE")
            self.assertEqual(result["unassociatedEvidenceCount"], 1)
            self.assertEqual(len(result["unassociatedEvidenceIds"]), 1)
            self.assertEqual(store.pending(), [(job.job_id, job.camera_id)])
            store.deliver(job.job_id, gateway)
            gateway.upload_unassociated_evidence.assert_called_once()
            self.assertEqual(gateway.upload_unassociated_evidence.call_args.args[0]["source"], "detector")

    def test_tracker_batch_is_persisted_before_delivery_and_replayed_with_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PendingEventStore(Path(directory) / "state.db")
            job = AnalysisJob(uuid4(), uuid4(), uuid4(), "https://spring/video")
            observation = Observation("GUN", 0, (0, 0, 10, 10))
            model = ModelResult("detector", observations=(observation,), duration_seconds=2)
            gateway = Mock()
            with patch("giacpe_ai.application.initial_capture", return_value={"failure": "GENERATION_FAILED"}):
                result = AnalysisCoordinator([], gateway, store)._send_tracks(job, (model,), [model], Path("sample.mp4"))
            gateway.send_detection_event.assert_not_called()
            self.assertEqual(store.pending(), [(job.job_id, job.camera_id)])
            PendingEventStore(Path(directory) / "state.db").deliver(job.job_id, gateway)
            self.assertEqual(gateway.send_detection_event.call_count, 2)
            self.assertEqual(gateway.send_detection_event.call_args_list[0].args[0]["initialCapture"],
                             {"failure": "GENERATION_FAILED"})
            gateway.complete_delivery.assert_called_once_with(job.job_id, result)

    def test_worker_keeps_job_running_until_pending_delivery_is_recovered(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.db"
            job, camera = uuid4(), uuid4()
            gateway = Mock()
            gateway.send_detection_event.side_effect = RuntimeError("network unavailable")
            gateway.download_video.side_effect = lambda job, dest: dest.write_bytes(b"video")
            analyzer = Mock(model_id="detector")
            analyzer.analyze.return_value = ModelResult("detector", signals=(Signal("GUN", 0.9, "detector"),))
            payload = {"jobId": str(job), "cameraId": str(camera), "videoId": str(uuid4()),
                       "videoDownloadUrl": "https://spring/video", "videoToken": "private-job-token"}
            with patch.dict("os.environ", {"GIACPE_PENDING_DB": str(path)}), \
                 patch("giacpe_ai.worker.SpringHttpGateway.from_job", return_value=gateway), \
                 patch("giacpe_ai.worker.configured_analyzers", return_value=[analyzer]):
                result = run_payload(payload)
            self.assertEqual(result["deliveryStatus"], "PENDING")
            self.assertEqual([call.args[1]["status"] for call in gateway.update_job_status.call_args_list], ["RUNNING"])
            self.assertNotIn(b"private-job-token", path.read_bytes())
            recovered = PendingEventStore(path)
            self.assertEqual(recovered.pending(), [(job, camera)])
            gateway.send_detection_event.side_effect = None
            recovered.deliver(job, gateway)
            gateway.complete_delivery.assert_called_once()
            self.assertEqual(recovered.pending(), [])

    def test_duplicate_job_recovers_queue_without_running_models_again(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.db"
            job, camera = uuid4(), uuid4()
            store = PendingEventStore(path)
            store.enqueue(job, camera, [{"eventId": str(uuid4())}], {"status": "ALERT_SENT"})
            payload = {"jobId": str(job), "cameraId": str(camera), "videoId": str(uuid4()),
                       "videoDownloadUrl": "https://spring/video", "videoToken": "private-job-token"}
            gateway = Mock()
            with patch.dict("os.environ", {"GIACPE_PENDING_DB": str(path)}), \
                 patch("giacpe_ai.worker.SpringHttpGateway.from_job", return_value=gateway), \
                 patch("giacpe_ai.worker.configured_analyzers") as analyzers:
                result = run_payload(payload)
            self.assertEqual(result["status"], "DELIVERY_RECOVERED")
            analyzers.assert_not_called()
            gateway.update_job_status.assert_not_called()

    def test_http_recovery_after_response_loss_keeps_original_event_id(self):
        class Handler(BaseHTTPRequestHandler):
            recorded = {}
            attempts = []
            fail = True
            completions = []

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/detection-events":
                    key = payload["eventId"]
                    self.attempts.append(key)
                    self.recorded.setdefault(key, payload)
                    self.send_response(503 if self.fail else 201)
                else:
                    self.completions.append(payload)
                    self.send_response(204)
                self.end_headers()

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory, patch("giacpe_ai.infrastructure.time.sleep"):
                path = Path(directory) / "state.db"
                job, camera = uuid4(), uuid4()
                first, second = {"eventId": str(uuid4())}, {"eventId": str(uuid4())}
                store = PendingEventStore(path)
                store.enqueue(job, camera, [first, second], {"status": "ALERT_SENT"})
                gateway = SpringHttpGateway(f"http://127.0.0.1:{server.server_port}", "test-token")
                with self.assertRaises(SpringRequestError):
                    store.deliver(job, gateway)
                Handler.fail = False
                PendingEventStore(path).deliver(job, gateway)
                self.assertEqual(list(Handler.recorded), [first["eventId"], second["eventId"]])
                self.assertEqual(Handler.attempts.count(first["eventId"]), 4)
                self.assertEqual(Handler.completions, [{"status": "ALERT_SENT"}])
                self.assertEqual(PendingEventStore(path).pending(), [])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
