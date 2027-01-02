import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from giacpe_ai.application import AnalysisCoordinator
from giacpe_ai.domain import AnalysisJob, ModelResult
from giacpe_ai.tracking import Observation
from giacpe_ai.video_timing import frame_seconds


class VisualDetectionTests(unittest.TestCase):
    def test_video_clock_uses_variable_frame_presentation_times(self):
        frames = [SimpleNamespace(time=value) for value in (2.0, 2.04, 2.18)]
        container = Mock()
        container.__enter__ = Mock(return_value=container)
        container.__exit__ = Mock(return_value=None)
        container.decode.return_value = frames
        av = SimpleNamespace(open=Mock(return_value=container))
        with patch.dict(sys.modules, {"av": av}):
            seconds = list(frame_seconds(Path("sample.mp4"), 30))
        for actual, expected in zip(seconds, (0.0, 0.04, 0.18)):
            self.assertAlmostEqual(actual, expected)

    def test_publishes_batches_and_empty_intervals_during_analysis(self):
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda field: {1: 200, 2: 100}[field]
        cv2 = SimpleNamespace(VideoCapture=Mock(return_value=capture),
                              CAP_PROP_FRAME_WIDTH=1, CAP_PROP_FRAME_HEIGHT=2)
        gateway = Mock()
        job = AnalysisJob(uuid4(), uuid4(), uuid4(), "https://spring.example/video")

        class ProgressiveAnalyzer:
            model_id = "yolo11m"

            def analyze_with_progress(self, path, item, on_frame):
                on_frame(5.0, ())
                on_frame(10.0, (Observation("GUN", 9.5, (20, 10, 100, 50), 0.8),))
                return ModelResult(self.model_id, duration_seconds=10.0)

        with patch.dict(sys.modules, {"cv2": cv2}):
            AnalysisCoordinator([ProgressiveAnalyzer()], gateway)._run_analyzers(Path("video.mp4"), job)
        self.assertEqual([call.args[4] for call in gateway.send_progress.call_args_list], [0, 5.0, 10.0, 10.0])
        gateway.send_visual_detections.assert_called_once()
        self.assertEqual(gateway.send_visual_detections.call_args.args[1], 0)

    def test_normalizes_and_delivers_detector_boxes(self):
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda field: {1: 200, 2: 100}[field]
        cv2 = SimpleNamespace(VideoCapture=Mock(return_value=capture),
                              CAP_PROP_FRAME_WIDTH=1, CAP_PROP_FRAME_HEIGHT=2)
        gateway = Mock()
        job = AnalysisJob(uuid4(), uuid4(), uuid4(), "https://spring.example/video")
        results = (
            ModelResult("yolo11m", observations=(Observation("GUN", 1.25, (20, 10, 100, 50), 0.8),)),
            ModelResult("qwen3-vl-2b-instruct"),
        )
        with patch.dict(sys.modules, {"cv2": cv2}):
            AnalysisCoordinator([], gateway)._send_visual_detections(job, Path("video.mp4"), results)
        gateway.send_visual_detections.assert_called_once()
        sent = gateway.send_visual_detections.call_args.args
        self.assertEqual(sent[0:2], (job, 0))
        self.assertEqual(sent[2][0]["second"], 1.25)
        self.assertEqual(sent[2][0]["box"], [0.1, 0.1, 0.5, 0.5])
        self.assertEqual(sent[2][0]["model"], "yolo11m")
        self.assertIn("id", sent[2][0])
        capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
