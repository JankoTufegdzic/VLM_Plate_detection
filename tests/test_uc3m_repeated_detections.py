from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from uc3m_yolo_finetuning.run_repeated_detections import (
    repeat_commands,
    summarize,
)


class RepeatedDetectionTests(unittest.TestCase):
    def test_commands_only_evaluate_and_aggregate_existing_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            commands = repeat_commands(
                root / "repeat",
                root / "prepared",
                root / "existing_checkpoints",
                root / "base.pt",
                [50, 100],
            )

        flattened = " ".join(part for command in commands for part in command)
        self.assertIn("evaluate_models.py", flattened)
        self.assertIn("aggregate_results.py", flattened)
        self.assertIn("--checkpoints-root", flattened)
        self.assertNotIn("run_training.py", flattened)
        self.assertNotIn("prepare_dataset.py", flattened)
        self.assertNotIn("run_all.py", flattened)

    def test_summary_uses_sample_sd_and_percentage_scale(self) -> None:
        common = {
            "training_images": 50,
            "annotated_plates": 62,
            "mean_plate_count_error": 0.1,
            "known_character_recall": 0.9,
            "masked_pattern_compatible_rate": 0.01,
            "localization_precision_iou50": 0.9,
            "localization_recall_iou50": 0.9,
            "localization_f1_iou50": 0.9,
            "localization_ap50": 0.9,
            "mean_matched_iou": 0.8,
            "mean_elapsed_seconds": 0.2,
        }
        rows = [
            {**common, "repeat": 1, "plate_count_accuracy": 0.8},
            {**common, "repeat": 2, "plate_count_accuracy": 0.9},
        ]

        numeric_rows, paper_rows = summarize(rows)
        numeric = numeric_rows[0]

        self.assertEqual(numeric["completed_repeats"], 2)
        self.assertEqual(numeric["plate_count_accuracy_mean"], 85.0)
        self.assertTrue(
            math.isclose(
                numeric["plate_count_accuracy_sample_sd"],
                7.0710678118654755,
                rel_tol=1e-12,
            )
        )
        self.assertEqual(paper_rows[0]["CA (%)"], "85.00 ± 7.07")


if __name__ == "__main__":
    unittest.main()
