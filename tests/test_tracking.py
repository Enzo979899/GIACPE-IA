import json
import importlib
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from giacpe_ai.tracking import ObjectTracker, Observation
from giacpe_ai.application import AnalysisCoordinator
from giacpe_ai.adapters.roboflow import RoboflowAnalyzer
from giacpe_ai.adapters.yolo11m import Yolo11mAnalyzer
from giacpe_ai.domain import AnalysisJob, Evidence, ModelResult
from giacpe_ai.infrastructure import SpringHttpGateway, SpringRequestError


class ObjectTrackerTests(unittest.TestCase):
    def test_sample_gun_detections_are_one_situation(self):
        tracker = ObjectTracker()
        observations = [
            Observation("GUN", 22.9, (100, 200, 140, 220)),
            Observation("GUN", 23.4, (110, 205, 160, 230)),
            Observation("GUN", 24.8, (145, 210, 215, 245)),
            Observation("GUN", 26.0, (170, 215, 250, 250)),
        ]
        events = [event for observation in observations for event in tracker.advance(observation.second, [observation])]
        events.extend(tracker.finish(29.8))
        self.assertEqual(len([event for event in events if event.kind == "INICIO"]), 1)
        self.assertEqual(len({event.situation_id for event in events}), 1)

    def test_one_unstable_box_stays_one_situation(self):
        tracker = ObjectTracker()
        first = tracker.advance(0, [Observation("GUN", 0, (0, 0, 10, 10))])[0]
        tracker.advance(1, [Observation("GUN", 1, (20, 20, 50, 50))])
        self.assertEqual(len(tracker.tracks), 1)
        self.assertIn(first.situation_id, tracker.tracks)

    def test_two_objects_and_absence(self):
        tracker = ObjectTracker()
        left, right = (0, 0, 10, 10), (20, 0, 30, 10)
        started = tracker.advance(0, [Observation("GUN", 0, left), Observation("GUN", 0, right)])
        self.assertEqual(len(started), 2)
        self.assertNotEqual(started[0].situation_id, started[1].situation_id)
        updates = tracker.advance(15, [Observation("GUN", 15, left)])
        self.assertEqual([(e.kind, e.situation_id, e.sequence) for e in updates],
                         [("ACTUALIZACION", started[0].situation_id, 2)])
        ended = tracker.advance(15.1, [Observation("GUN", 15.1, left)])
        self.assertEqual([(e.kind, e.situation_id, e.sequence) for e in ended],
                         [("FIN_SEGUIMIENTO", started[1].situation_id, 2)])
        new = tracker.advance(16, [Observation("GUN", 16, left), Observation("GUN", 16, right)])
        self.assertEqual(len(new), 1)
        self.assertNotEqual(new[0].situation_id, started[1].situation_id)

    def test_rejects_out_of_order_observations(self):
        tracker = ObjectTracker()
        tracker.advance(2, [])
        with self.assertRaises(ValueError):
            tracker.advance(1, [])

    def test_motion_occlusion_and_ordered_updates(self):
        tracker = ObjectTracker()
        box = lambda x: (x, 0, x + 10, 10)
        start = tracker.advance(0, [Observation("GUN", 0, box(0))])[0]
        self.assertEqual(tracker.advance(1, [Observation("GUN", 1, box(8))]), [])
        updates = tracker.advance(6, [Observation("GUN", 6, box(24))])
        self.assertEqual([(e.kind, e.situation_id, e.sequence) for e in updates],
                         [("ACTUALIZACION", start.situation_id, 2)])
        end = tracker.finish(7)
        self.assertEqual((end[0].kind, end[0].situation_id, end[0].sequence),
                         ("FIN_SEGUIMIENTO", start.situation_id, 3))

    def test_two_objects_remain_separate_while_moving(self):
        tracker = ObjectTracker()
        first = tracker.advance(0, [Observation("GUN", 0, (0, 0, 10, 10)),
                                    Observation("GUN", 0, (40, 0, 50, 10))])
        self.assertEqual(tracker.advance(1, [Observation("GUN", 1, (8, 0, 18, 10)),
                                             Observation("GUN", 1, (32, 0, 42, 10))]), [])
        self.assertEqual(set(tracker.tracks), {first[0].situation_id, first[1].situation_id})

    def test_updates_are_sent_to_spring_in_sequence(self):
        job = AnalysisJob(uuid4(), uuid4(), uuid4(), "https://example.test/video")
        box = (0, 0, 10, 10)
        model = ModelResult("yolo11m", observations=(Observation("GUN", 0, box),
            Observation("GUN", 5, box), Observation("GUN", 10, box)), duration_seconds=11)
        gateway = Mock()
        events = AnalysisCoordinator([], gateway)._send_tracks(job, (model,), [model])["events"]
        self.assertEqual([e["kind"] for e in events], ["INICIO", "ACTUALIZACION", "ACTUALIZACION", "FIN_SEGUIMIENTO"])
        self.assertEqual([e["sequence"] for e in events], [1, 2, 3, 4])
        self.assertEqual(len({e["situationId"] for e in events}), 1)
        self.assertEqual(gateway.send_detection_event.call_count, 4)
        self.assertEqual([e["videoSecond"] for e in events], [0, 5, 10, 11])
        self.assertNotIn("videoSecond", gateway.send_detection_event.call_args_list[0].args[0])

    @patch("giacpe_ai.application.initial_capture")
    def test_initial_frame_is_bound_to_each_new_situation(self, capture):
        capture.side_effect = [{"mediaType": "image/jpeg", "contentBase64": "YWJj"},
                               {"failure": "GENERATION_FAILED"}]
        job = AnalysisJob(uuid4(), uuid4(), uuid4(), "https://example.test/video")
        model = ModelResult("yolo11m", observations=(Observation("GUN", 0, (0, 0, 10, 10)),
            Observation("GUN", 1, (100, 0, 110, 10))), duration_seconds=2)
        gateway = Mock()
        result = AnalysisCoordinator([], gateway)._send_tracks(job, (model,), [model], Path("sample.mp4"))
        starts = [call.args[0] for call in gateway.send_detection_event.call_args_list if call.args[0]["kind"] == "INICIO"]
        self.assertEqual(len(starts), 2)
        self.assertEqual(starts[0]["initialCapture"]["contentBase64"], "YWJj")
        self.assertEqual(starts[1]["initialCapture"]["failure"], "GENERATION_FAILED")
        self.assertNotEqual(starts[0]["situationId"], starts[1]["situationId"])
        self.assertTrue(all("initialCapture" not in event for event in result["events"]))

    def test_evidence_is_matched_to_observation_not_to_first_object(self):
        job = AnalysisJob(uuid4(), uuid4(), uuid4(), "https://example.test/video")
        first = Observation("GUN", 0, (0, 0, 10, 10))
        second = Observation("GUN", 0, (40, 0, 50, 10))
        update = Observation("GUN", 5, (40, 0, 50, 10))
        model = ModelResult("detector", observations=(first, second, update), duration_seconds=6,
            evidence=(Evidence("image/jpeg", b"initial", observation=second),
                      Evidence("image/jpeg", b"update", kind="UPDATE_CAPTURE", observation=update),
                      Evidence("video/mp4", b"clip", kind="SELECTED_CLIP", observation=second)))
        gateway = Mock()
        result = AnalysisCoordinator([], gateway)._send_tracks(job, (model,), [model])
        events = [call.args[0] for call in gateway.send_detection_event.call_args_list]
        starts = [event for event in events if event["kind"] == "INICIO"]
        updates = [event for event in events if event["kind"] == "ACTUALIZACION"]
        self.assertNotIn("initialCapture", starts[0])
        self.assertEqual(starts[1]["initialCapture"]["contentBase64"], "aW5pdGlhbA==")
        self.assertEqual(updates[0]["situationId"], starts[1]["situationId"])
        self.assertEqual(updates[0]["updateCapture"]["contentBase64"], "dXBkYXRl")
        gateway.upload_evidence.assert_called_once()
        self.assertEqual(str(gateway.upload_evidence.call_args.args[0]), starts[1]["eventId"])
        self.assertEqual(gateway.upload_evidence.call_args.args[1].content, b"clip")
        self.assertEqual(result["unassociatedEvidenceCount"], 0)

    def test_evidence_gateway_uses_backend_http_contract(self):
        gateway = SpringHttpGateway("https://spring.example", "token")
        gateway._open = Mock()
        event_id = uuid4()
        gateway.upload_evidence(event_id, Evidence("video/mp4", b"clip", "SELECTED_CLIP"))
        request = gateway._open.call_args.args[0]
        self.assertEqual(request.get_method(), "PUT")
        self.assertTrue(request.full_url.endswith(f"/{event_id}/evidence/SELECTED_CLIP"))

    def test_intermediate_evidence_creates_its_own_update(self):
        job = AnalysisJob(uuid4(), uuid4(), uuid4(), "https://example.test/video")
        initial = Observation("GUN", 0, (0, 0, 10, 10))
        update = Observation("GUN", 2, (0, 0, 10, 10))
        model = ModelResult("detector", observations=(initial, update), duration_seconds=3,
            evidence=(Evidence("image/jpeg", b"update", kind="UPDATE_CAPTURE", observation=update),))
        gateway = Mock()
        result = AnalysisCoordinator([], gateway)._send_tracks(job, (model,), [model])
        events = [call.args[0] for call in gateway.send_detection_event.call_args_list]
        self.assertEqual([event["kind"] for event in events], ["INICIO", "ACTUALIZACION", "FIN_SEGUIMIENTO"])
        self.assertEqual([event["sequence"] for event in events], [1, 2, 3])
        self.assertEqual(events[1]["updateCapture"]["contentBase64"], "dXBkYXRl")
        self.assertEqual(result["unassociatedEvidenceCount"], 0)

    def test_ambiguous_evidence_is_not_assigned_to_an_arbitrary_object(self):
        job = AnalysisJob(uuid4(), uuid4(), uuid4(), "https://example.test/video")
        obs = Observation("GUN", 0, (0, 0, 10, 10))
        model = ModelResult("detector", observations=(obs, obs), duration_seconds=1,
                            evidence=(Evidence("image/jpeg", b"image", observation=obs),))
        gateway = Mock()
        result = AnalysisCoordinator([], gateway)._send_tracks(job, (model,), [model])
        starts = [call.args[0] for call in gateway.send_detection_event.call_args_list
                  if call.args[0]["kind"] == "INICIO"]
        self.assertEqual(len(starts), 2)
        self.assertTrue(all("initialCapture" not in event for event in starts))
        self.assertEqual(result["unassociatedEvidenceCount"], 1)
        gateway.upload_unassociated_evidence.assert_called_once()
        item = gateway.upload_unassociated_evidence.call_args.args[0]
        self.assertEqual(item["contentBase64"], "aW1hZ2U=")
        self.assertEqual(item["observation"]["box"], [0, 0, 10, 10])

    @patch("giacpe_ai.infrastructure.time.sleep")
    def test_retry_reuses_identical_event_id_after_transient_failure(self, sleep):
        gateway = SpringHttpGateway("https://spring.example", "token")
        gateway._request_json = Mock(side_effect=[SpringRequestError("timeout", retryable=True), None])
        payload = {"eventId": str(uuid4()), "sequence": 1}
        gateway.send_detection_event(payload)
        self.assertEqual(gateway._request_json.call_count, 2)
        self.assertEqual(gateway._request_json.call_args_list[0].args[1],
                         gateway._request_json.call_args_list[1].args[1])

    @patch("giacpe_ai.infrastructure.time.sleep")
    def test_non_retryable_detection_failure_is_not_replayed(self, sleep):
        gateway = SpringHttpGateway("https://spring.example", "token")
        gateway._request_json = Mock(side_effect=SpringRequestError("forbidden"))
        with self.assertRaises(SpringRequestError):
            gateway.send_detection_event({"eventId": str(uuid4())})
        self.assertEqual(gateway._request_json.call_count, 1)

    def test_selects_credentials_by_camera_and_rejects_missing_camera(self):
        first, second = uuid4(), uuid4()
        values = {"SPRING_BASE_URL": "https://spring.example",
                  "SPRING_CAMERA_TOKENS_JSON": json.dumps({str(first): "first", str(second): "second"})}
        with patch.dict("os.environ", values, clear=True):
            self.assertEqual(SpringHttpGateway.from_env(first).token, "first")
            self.assertEqual(SpringHttpGateway.from_env(second).token, "second")
            with self.assertRaisesRegex(RuntimeError, "token configurado"):
                SpringHttpGateway.from_env(uuid4())


    def test_end_to_end_events_and_multi_detector_deduplication(self):
        job = AnalysisJob(uuid4(), uuid4(), uuid4(), "https://example.test/video")
        box1, box2 = (0, 0, 10, 10), (20, 0, 30, 10)
        first = ModelResult("yolo11m", observations=(Observation("GUN", 0, box1),
            Observation("GUN", 0, box2), Observation("GUN", 16, box1)), duration_seconds=17)
        second = ModelResult("roboflow", observations=(Observation("GUN", 0, box1),), duration_seconds=17)
        gateway = Mock()
        result = AnalysisCoordinator([], gateway)._send_tracks(job, (first, second), [first, second])
        events = result["events"]
        self.assertEqual([e["kind"] for e in events], ["INICIO", "INICIO", "FIN_SEGUIMIENTO", "FIN_SEGUIMIENTO", "INICIO", "FIN_SEGUIMIENTO"])
        self.assertEqual([e.get("endReason") for e in events if e["kind"] == "FIN_SEGUIMIENTO"], ["ABSENCE", "ABSENCE", "END_OF_VIDEO"])
        self.assertEqual(gateway.send_detection_event.call_count, 6)
        self.assertEqual(len({e["eventId"] for e in events}), 6)
        self.assertTrue(all(e["cameraId"] == str(job.camera_id) for e in events))

    def test_roboflow_extracts_frame_coordinates(self):
        detector = Mock()
        def analyze(path, frame_callback):
            frame_callback({"second": 1.0, "predictions": [
                {"class": "gun", "x": 5, "y": 5, "width": 10, "height": 8},
                {"class": "knife", "x": 30, "y": 30, "width": 10, "height": 10},
            ]})
            return {"complete": True, "framesProcessed": 60, "fps": 30}
        detector.analizar_video.side_effect = analyze
        with patch.dict("sys.modules", {"Guardian_Roboflow_Video": detector}):
            result = RoboflowAnalyzer().analyze(Path("video.mp4"), Mock())
        self.assertEqual(result.observations, (Observation("GUN", 1.0, (0, 1, 10, 9)),))
        self.assertEqual(result.duration_seconds, 2)

    def test_merge_uses_chronological_order_between_detectors(self):
        job = AnalysisJob(uuid4(), uuid4(), uuid4(), "https://example.test/video")
        box = (0, 0, 10, 10)
        first = ModelResult("yolo11m", observations=(Observation("GUN", 1, box),
            Observation("GUN", 6, box)), duration_seconds=10)
        second = ModelResult("roboflow", observations=(Observation("GUN", 0, box),
            Observation("GUN", 5, box)), duration_seconds=10)
        events = AnalysisCoordinator([], Mock())._send_tracks(job, (first, second), [first, second])["events"]
        self.assertEqual([event["videoSecond"] for event in events], [0, 5, 10])

    def test_roboflow_callback_does_not_accumulate_frame_records(self):
        cv2 = Mock(CAP_PROP_FPS=1, CAP_PROP_FRAME_WIDTH=2, CAP_PROP_FRAME_HEIGHT=3, CAP_PROP_FRAME_COUNT=4)
        capture = cv2.VideoCapture.return_value
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda prop: {1: 30, 2: 100, 3: 100, 4: 2}[prop]
        capture.read.side_effect = [(True, object()), (True, object()), (False, None)]
        with patch.dict(sys.modules, {"cv2": cv2}), patch.object(Path, "is_file", return_value=True):
            sys.modules.pop("Guardian_Roboflow_Video", None)
            module = importlib.import_module("Guardian_Roboflow_Video")
            received = []
            with patch.object(module, "detectar", return_value={"predictions": []}):
                result = module.analizar_video(Path("video.mp4"), frame_callback=received.append)
            sys.modules.pop("Guardian_Roboflow_Video", None)
        self.assertTrue(result["complete"])
        self.assertEqual(result["framesProcessed"], 2)
        self.assertEqual(result["frames"], [])
        self.assertEqual(len(received), 2)

    def test_yolo_extracts_frame_coordinates(self):
        item = Mock()
        item.cls = [Mock(item=Mock(return_value=0))]
        item.conf = [Mock(item=Mock(return_value=0.9))]
        item.xyxy = [Mock(tolist=Mock(return_value=[0, 1, 10, 9]))]
        frame = Mock(names={0: "gun"}, boxes=[item])
        ultralytics = Mock()
        ultralytics.YOLO.return_value.predict.return_value = [frame]
        cv2 = Mock()
        cv2.VideoCapture.return_value.get.return_value = 30
        with patch.dict("sys.modules", {"ultralytics": ultralytics, "cv2": cv2}):
            result = Yolo11mAnalyzer(Path("model.pt")).analyze(Path("video.mp4"), Mock())
        self.assertEqual(result.observations, (Observation("GUN", 0, (0, 1, 10, 9), 0.9, 0),))
