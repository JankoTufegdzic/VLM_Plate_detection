from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from run_repeated_paper_tables import (
    TABLE2_ORDER,
    TABLE2_METRICS,
    VLM_MODELS,
    aggregate,
    create_table2_configs,
    export_completed_detection_table,
    external_rows,
    run_vlm_with_retries,
    summarize,
    table2_commands,
    table3_commands,
)


class RepeatedPaperTablesTests(unittest.TestCase):
    def test_workflow_commands_are_inference_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repeat_root = Path(directory)
            configs = create_table2_configs(repeat_root)
            commands = [*table2_commands(configs), *table3_commands(repeat_root)]
            vlm_config = configs["vlm"].read_text(encoding="utf-8")

        flattened = " ".join(part for command in commands for part in command)
        self.assertIn("run_vlm_resumable.py", flattened)
        self.assertIn("run_yolo_analysis.py", flattened)
        self.assertIn("run_yolo_ocr_analysis.py", flattened)
        self.assertNotIn("run_training.py", flattened)
        self.assertNotIn("prepare_dataset.py", flattened)
        self.assertIn("- one_stage", vlm_config)
        self.assertNotIn("two_stage_count_conditioned", vlm_config)

    def test_summary_uses_percentage_scale_and_sample_sd(self) -> None:
        rows = [
            {
                "repeat": 1,
                "approach": "model",
                "strict": 0.8,
                "em": 0.8,
                "cer": 0.2,
                "rr": 0.8,
                "ca": 0.8,
                "time": 1.0,
            },
            {
                "repeat": 2,
                "approach": "model",
                "strict": 0.9,
                "em": 0.9,
                "cer": 0.1,
                "rr": 0.9,
                "ca": 0.9,
                "time": 1.2,
            },
        ]

        numeric, paper = summarize(rows, ["model"], TABLE2_METRICS)

        self.assertEqual(numeric[0]["strict_mean"], 85.0)
        self.assertTrue(
            math.isclose(numeric[0]["strict_sample_sd"], 7.0710678118654755)
        )
        self.assertEqual(paper[0]["Strict"], "85.00 ± 7.07")
        self.assertEqual(paper[0]["Time (s)"], "1.100 ± 0.141")

    def test_external_rows_selects_one_stage_and_yolo(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            rows = [
                {"model": f"VLM | {model} [one stage]", "pipeline": "VLM"}
                for model in VLM_MODELS
            ] + [
                {
                    "model": "VLM | qwen3-vl:8b-instruct [two stage count conditioned]",
                    "pipeline": "VLM",
                },
                {
                    "model": "detector + recognizer",
                    "pipeline": "YOLO11x + OCR",
                },
            ]
            path.write_text(json.dumps(rows), encoding="utf-8")

            selected = external_rows(path)

        self.assertIn("Qwen3-VL 8B Instruct", selected)
        self.assertIn("YOLO11x + FastPlateOCR", selected)
        self.assertEqual(len(selected), 7)

    def test_table2_aggregation_is_independent_of_tables3_to5(self) -> None:
        raw_rows = []
        for repeat in (1, 2):
            for approach in TABLE2_ORDER:
                raw_rows.append(
                    {
                        "repeat": repeat,
                        "approach": approach,
                        "strict": 0.8,
                        "em": 0.7,
                        "cer": 0.2,
                        "rr": 0.9,
                        "ca": 0.95,
                        "time": 1.0 + repeat / 10,
                    }
                )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch(
                "run_repeated_paper_tables.completed_table_rows",
                return_value=raw_rows,
            ):
                completed = aggregate(output, repeats=2, tables=(2,))

            aggregate_dir = output / "aggregate"
            self.assertEqual(completed, 2)
            self.assertTrue((aggregate_dir / "table2_mean_sd.csv").is_file())
            self.assertTrue((aggregate_dir / "paper_table_2_mean_sd.xlsx").is_file())
            self.assertFalse((aggregate_dir / "table3_mean_sd.csv").exists())
            self.assertFalse((aggregate_dir / "paper_tables_2_to_5_mean_sd.xlsx").exists())

    def test_tables4_and5_export_existing_results_without_detection(self) -> None:
        columns = [
            "Training images",
            "Annotated plates",
            "Completed repeats",
            "CA (%)",
            "MAE",
            "KCR (%)",
            "MPC (%)",
            "Precision@0.50 (%)",
            "Recall@0.50 (%)",
            "F1@0.50 (%)",
            "AP50 (%)",
            "Mean matched IoU (%)",
            "Time (s/image)",
        ]
        values = [
            "0",
            "0",
            "10",
            "88.10 ± 0.00",
            "0.1443 ± 0.0000",
            "88.49 ± 0.00",
            "1.43 ± 0.00",
            "90.17 ± 0.00",
            "85.95 ± 0.00",
            "88.01 ± 0.00",
            "83.87 ± 0.00",
            "68.11 ± 0.00",
            "0.2433 ± 0.0042",
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "completed.csv"
            source.write_text(
                ",".join(columns) + "\n" + ",".join(values) + "\n",
                encoding="utf-8-sig",
            )

            table4 = export_completed_detection_table(4, root / "table4", source)
            table5 = export_completed_detection_table(5, root / "table5", source)

            self.assertTrue(table4["xlsx"].is_file())
            self.assertTrue(table5["xlsx"].is_file())
            self.assertIn("CA (%)", table4["csv"].read_text(encoding="utf-8-sig"))
            self.assertIn(
                "Precision@0.50 (%)", table5["csv"].read_text(encoding="utf-8-sig")
            )

    def test_vlm_errors_are_retried_in_new_resumable_passes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "vlm"
            output.mkdir()
            config = root / "vlm.yaml"
            config.write_text(
                f"output:\n  results_dir: '{output.as_posix()}'\n", encoding="utf-8"
            )
            raw = output / "raw_results.json"
            attempts = 0

            def fake_run(*_args, **_kwargs) -> None:
                nonlocal attempts
                attempts += 1
                error = (
                    {"error": "runner stopped", "fatal_error": True}
                    if attempts == 1
                    else {"error": None, "fatal_error": False}
                )
                raw.write_text(json.dumps([error]), encoding="utf-8")

            command = ["python", "-u", "run_vlm_resumable.py", "--config", str(config)]
            with patch("run_repeated_paper_tables.run_command", side_effect=fake_run):
                run_vlm_with_retries(command, root / "experiment.log", {}, max_passes=3)

            self.assertEqual(attempts, 2)


if __name__ == "__main__":
    unittest.main()
