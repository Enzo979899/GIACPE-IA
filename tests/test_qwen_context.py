import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from giacpe_ai.adapters.qwen import QwenContextAnalyzer, parse_confirmed_detection_types, parse_start_second, parse_verdict
from giacpe_ai.domain import ModelResult
from giacpe_ai.sampling import sample_frame_indices
from giacpe_ai.tracking import Observation


class QwenContextTests(unittest.TestCase):
    def test_confirmed_types_are_strict_and_limited(self):
        self.assertEqual(parse_confirmed_detection_types("TIPOS_CONFIRMADOS:\nPistola, KNIFE, FIRE"), ("GUN", "FIRE"))
        self.assertEqual(parse_confirmed_detection_types("TIPOS_CONFIRMADOS: NINGUNO"), ())

    def test_start_second_parser_requires_one_clear_value(self):
        self.assertEqual(parse_start_second("MOMENTO_INICIO_APROXIMADO: 23,5 s"), 23.5)
        self.assertIsNone(parse_start_second("MOMENTO_INICIO_APROXIMADO: INDETERMINADO"))
        self.assertIsNone(parse_start_second(
            "MOMENTO_INICIO_APROXIMADO: 1\nMOMENTO_INICIO_APROXIMADO: 2"))

    def test_strict_verdict_parser_fails_to_indeterminate(self):
        self.assertEqual(parse_verdict("VALORACIÓN:\nPOSIBLE_INCIDENTE\n"), "POSIBLE_INCIDENTE")
        self.assertEqual(parse_verdict("VALORACION: SIN_INDICIOS"), "SIN_INDICIOS")
        self.assertEqual(parse_verdict("no clear answer"), "INDETERMINADO")
        self.assertEqual(parse_verdict("VALORACIÓN: SIN_INDICIOS\nVALORACIÓN: POSIBLE_INCIDENTE"), "INDETERMINADO")

    def test_receives_other_models_candidates_and_returns_report(self):
        helper = Mock()
        helper.analizar_video.return_value = {"documentType": "qwen.context.es.v1",
            "payload": {"text": "VALORACIÓN:\nPOSIBLE_INCIDENTE\nTIPOS_CONFIRMADOS: Pistola\n"
                                  "MOMENTO_INICIO_APROXIMADO: 1"}, "metrics": {"framesSampled": 8}}
        detector = ModelResult("roboflow", observations=(Observation("GUN", 1, (0, 0, 10, 10), 0.75),
                                                          Observation("GUN", 3, (0, 0, 10, 10), 0.9)))
        with patch.dict("sys.modules", {"Guardian_Qwen3_Analisis_Contexto": helper}):
            result = QwenContextAnalyzer(Path("model")).analyze_with_candidates(Path("video"), Mock(), (detector,))
        self.assertEqual(result.context_document.payload["verdict"], "POSIBLE_INCIDENTE")
        self.assertEqual(result.context_document.payload["status"], "AVAILABLE")
        self.assertEqual(result.context_document.payload["confirmedStartSecond"], 1.0)
        summary = helper.analizar_video.call_args.kwargs["detector_context"]
        self.assertEqual(summary[0]["modelId"], "roboflow")
        self.assertEqual(summary[0]["maxConfidence"], 0.9)
        self.assertIn(3, helper.analizar_video.call_args.kwargs["candidate_seconds"])

    def test_model_failure_returns_explicit_indeterminate_report(self):
        helper = Mock()
        helper.analizar_video.side_effect = RuntimeError("model unavailable")
        with patch.dict("sys.modules", {"Guardian_Qwen3_Analisis_Contexto": helper}):
            result = QwenContextAnalyzer(Path("model")).analyze_with_candidates(Path("video"), Mock(), ())
        self.assertEqual(result.context_document.payload["status"], "UNAVAILABLE")
        self.assertEqual(result.context_document.payload["verdict"], "INDETERMINADO")

    def test_sampling_includes_relevant_moments_with_bounded_frame_count(self):
        indices = sample_frame_indices(1800, 60, [2.0, 2.1, 21.0, 29.99])
        self.assertLessEqual(len(indices), 8)
        self.assertEqual(indices, sorted(set(indices)))
        self.assertIn(120, indices)
        self.assertTrue(all(0 <= index < 1800 for index in indices))
        self.assertEqual(sample_frame_indices(3, 30, [0.09]), [0, 1, 2])
