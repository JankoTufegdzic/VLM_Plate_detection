"""Tests for the count-conditioned VLM inference path."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from openpyxl import load_workbook

from src.detector import PlateDetector, TWO_STAGE_METHOD
from src.evaluator import evaluate
from src.excel_report import save_excel_report
from src.utils import parse_plate_count_output


class FakeOllamaClient:
    """Return queued JSON responses while retaining request arguments."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        content = self.responses.pop(0)
        return SimpleNamespace(message=SimpleNamespace(content=content))


class PlateCountParserTests(unittest.TestCase):
    def test_parses_non_negative_integer(self) -> None:
        self.assertEqual(parse_plate_count_output('{"plate_count": 2}'), 2)
        self.assertEqual(parse_plate_count_output('{"plate_count": 0}'), 0)

    def test_rejects_invalid_count_values_and_extra_fields(self) -> None:
        invalid_outputs = [
            '{"plate_count": -1}',
            '{"plate_count": true}',
            '{"plate_count": 2.0}',
            '{"plate_count": 1, "plates": []}',
            '{"count": 1}',
        ]
        for output in invalid_outputs:
            with self.subTest(output=output):
                with self.assertRaises(ValueError):
                    parse_plate_count_output(output)


class TwoStageDetectorTests(unittest.TestCase):
    def make_detector(self, responses: list[str]) -> tuple[
        PlateDetector,
        FakeOllamaClient,
    ]:
        detector = PlateDetector(
            model="test-vlm",
            prompt="one-stage prompt",
            count_prompt="count plates only",
            count_conditioned_prompt=(
                "Find exactly {plate_count} plates and return "
                "{plate_count} list items."
            ),
        )
        client = FakeOllamaClient(responses)
        detector.client = client
        return detector, client

    @patch("src.detector.load_image_as_base64", return_value="encoded-image")
    def test_count_is_injected_into_second_prompt(self, _mock_image) -> None:
        detector, client = self.make_detector(
            [
                '{"plate_count": 2}',
                '{"plates": ["BG123AB", null]}',
            ]
        )

        result = detector.detect("example.jpg", method=TWO_STAGE_METHOD)

        self.assertIsNone(result["error"])
        self.assertEqual(result["stage1_plate_count"], 2)
        self.assertEqual(result["plates"], ["BG123AB", None])
        self.assertEqual(result["predicted"], "BG123AB_")
        self.assertTrue(result["count_consistent"])
        self.assertIsNotNone(result["stage1_elapsed_seconds"])
        self.assertIsNotNone(result["stage2_elapsed_seconds"])
        self.assertIsNotNone(result["elapsed_seconds"])
        self.assertEqual(len(client.calls), 2)

        second_prompt = client.calls[1]["messages"][0]["content"]
        self.assertNotIn("{plate_count}", second_prompt)
        self.assertIn("exactly 2 plates", second_prompt)
        second_schema = client.calls[1]["format"]["properties"]["plates"]
        self.assertEqual(second_schema["minItems"], 2)
        self.assertEqual(second_schema["maxItems"], 2)

    @patch("src.detector.load_image_as_base64", return_value="encoded-image")
    def test_stage_one_parse_error_is_preserved(self, _mock_image) -> None:
        detector, client = self.make_detector(['{"plate_count": "two"}'])

        result = detector.detect("example.jpg", method=TWO_STAGE_METHOD)

        self.assertIn("Stage 1 count failed", result["error"])
        self.assertEqual(result["stage1_raw_output"], '{"plate_count": "two"}')
        self.assertIsNone(result["stage1_plate_count"])
        self.assertIsNotNone(result["elapsed_seconds"])
        self.assertEqual(len(client.calls), 1)

    @patch("src.detector.load_image_as_base64", return_value="encoded-image")
    def test_zero_count_produces_empty_plate_list(self, _mock_image) -> None:
        detector, client = self.make_detector(
            [
                '{"plate_count": 0}',
                '{"plates": []}',
            ]
        )

        result = detector.detect("no-plate.jpg", method=TWO_STAGE_METHOD)

        self.assertIsNone(result["error"])
        self.assertEqual(result["stage1_plate_count"], 0)
        self.assertEqual(result["plates"], [])
        self.assertEqual(result["predicted"], "NONE")
        self.assertTrue(result["count_consistent"])
        second_schema = client.calls[1]["format"]["properties"]["plates"]
        self.assertEqual(second_schema["minItems"], 0)
        self.assertEqual(second_schema["maxItems"], 0)


class TwoStageEvaluationTests(unittest.TestCase):
    def make_results(self) -> list[dict]:
        return [
            {
                "filename": "BG123AB.jpg",
                "model": "test-vlm",
                "method": "one_stage",
                "raw_output": '{"plates": ["BG123AB"]}',
                "plates": ["BG123AB"],
                "predicted": "BG123AB",
                "elapsed_seconds": 1.0,
                "error": None,
            },
            {
                "filename": "BG123AB.jpg",
                "model": "test-vlm",
                "method": TWO_STAGE_METHOD,
                "raw_output": '{"plates": ["BG123AB"]}',
                "plates": ["BG123AB"],
                "predicted": "BG123AB",
                "elapsed_seconds": 2.0,
                "error": None,
                "stage1_plate_count": 1,
                "stage1_raw_output": '{"plate_count": 1}',
                "stage1_elapsed_seconds": 0.75,
                "stage2_elapsed_seconds": 1.25,
                "count_consistent": True,
            },
        ]

    def test_methods_are_reported_as_separate_approaches(self) -> None:
        results = self.make_results()
        summary = evaluate(results, {"BG123AB.jpg": "BG123AB"})

        self.assertEqual(len(summary), 2)
        one_stage = summary["test-vlm [one stage]"]
        two_stage = summary[
            "test-vlm [two stage count conditioned]"
        ]
        self.assertIsNone(one_stage["stage1_count_accuracy"])
        self.assertEqual(two_stage["stage1_output_success_rate"], 1.0)
        self.assertEqual(two_stage["stage1_count_accuracy"], 1.0)
        self.assertEqual(two_stage["count_consistency_rate"], 1.0)
        self.assertEqual(two_stage["good_rate_given_stage1_correct"], 1.0)
        self.assertEqual(two_stage["mean_stage1_elapsed_seconds"], 0.75)
        self.assertEqual(two_stage["mean_stage2_elapsed_seconds"], 1.25)

    def test_excel_report_contains_intermediate_stage_fields(self) -> None:
        results = self.make_results()
        ground_truth = {"BG123AB.jpg": "BG123AB"}
        summary = evaluate(results, ground_truth)

        with TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "report.xlsx"
            save_excel_report(
                results,
                summary,
                ground_truth,
                output_path,
            )
            workbook = load_workbook(output_path, read_only=True)
            worksheet = workbook["Per Image"]
            headers = [cell.value for cell in next(worksheet.iter_rows())]
            rows = list(worksheet.iter_rows(min_row=2, values_only=True))
            workbook.close()

        self.assertIn("Stage 1 Predicted Count", headers)
        self.assertIn("Stage 1 Raw Output", headers)
        self.assertIn("Stage 2 Time (s)", headers)
        self.assertEqual(rows[1][0], "test-vlm [two stage count conditioned]")
        self.assertEqual(
            rows[1][headers.index("Stage 1 Predicted Count")],
            1,
        )


if __name__ == "__main__":
    unittest.main()
