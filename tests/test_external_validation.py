from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from merge_vlm_yolo_results import pipeline_for_model
from src.external_datasets import (
    OPENALPR_NAME,
    UC3M_NAME,
    build_external_manifest,
)
from src.external_evaluator import (
    evaluate_external_results,
    save_external_report,
)
from src.utils import dataset_images_and_ground_truth


class ExternalDatasetAdapterTests(unittest.TestCase):
    def test_openalpr_native_annotation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir = root / "other_datasets" / "OpenALPR-EU"
            dataset_dir.mkdir(parents=True)
            Image.new("RGB", (100, 50)).save(dataset_dir / "sample.jpg")
            (dataset_dir / "sample.txt").write_text(
                "sample.jpg\t10\t12\t30\t10\tab-123-cd\n",
                encoding="utf-8",
            )

            manifest = build_external_manifest(
                OPENALPR_NAME, repository_root=root
            )

            self.assertEqual(manifest["image_count"], 1)
            self.assertEqual(manifest["plate_count"], 1)
            self.assertEqual(
                manifest["records"][0]["ground_truth"], "AB123CD"
            )
            self.assertEqual(
                manifest["records"][0]["plates"][0]["bbox_xyxy"],
                [10, 12, 40, 22],
            )

    def test_uc3m_metadata_and_masks_are_not_full_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_root = (
                root / "other_datasets" / "UC3M-LP" / "UC3M-LP"
            )
            split_dir = dataset_root / "test"
            split_dir.mkdir(parents=True)
            (dataset_root / "test.txt").write_text(
                "00000\n", encoding="utf-8"
            )
            Image.new("RGB", (100, 50)).save(split_dir / "00000.jpg")
            annotation = {
                "imagePath": "different.jpg",
                "lps": [
                    {
                        "lp_id": "AN-AB*12",
                        "poly_coord": [
                            [10, 10],
                            [40, 10],
                            [40, 20],
                            [10, 20],
                        ],
                        "characters": [
                            {"char_id": value} for value in "AB12"
                        ],
                    }
                ],
            }
            (split_dir / "00000.json").write_text(
                json.dumps(annotation), encoding="utf-8"
            )

            manifest = build_external_manifest(
                UC3M_NAME, repository_root=root
            )
            plate = manifest["records"][0]["plates"][0]

            self.assertEqual(plate["metadata_code"], "AN")
            self.assertEqual(plate["text_pattern"], "AB*12")
            self.assertEqual(plate["known_text"], "AB12")
            self.assertIsNone(plate["text"])
            self.assertEqual(
                manifest["records"][0]["ground_truth"], "--1"
            )
            self.assertEqual(manifest["fully_readable_plate_count"], 0)
            self.assertEqual(manifest["masked_plate_count"], 1)

    def test_manifest_restricts_native_image_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (10, 10)).save(root / "keep.jpg")
            Image.new("RGB", (10, 10)).save(root / "ignore.jpg")
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "records": [
                            {
                                "filename": "keep.jpg",
                                "ground_truth": "ABC123",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            images, ground_truth = dataset_images_and_ground_truth(
                root, ground_truth_manifest=manifest_path
            )

            self.assertEqual([image.name for image in images], ["keep.jpg"])
            self.assertEqual(ground_truth, {"keep.jpg": "ABC123"})


class ExternalEvaluatorTests(unittest.TestCase):
    def test_merge_maps_method_qualified_vlm_to_pipeline(self) -> None:
        results = [
            {
                "model": "VLM | test-vlm",
                "method": "one_stage",
                "pipeline": "VLM",
            }
        ]
        self.assertEqual(
            pipeline_for_model(
                "VLM | test-vlm [one stage]",
                results,
            ),
            "VLM",
        )

    def test_masked_text_and_localization_metrics(self) -> None:
        manifest = {
            "records": [
                {
                    "filename": "image.jpg",
                    "ground_truth": "--1",
                    "plates": [
                        {
                            "text": None,
                            "text_pattern": "AB*12",
                            "known_text": "AB12",
                            "is_fully_readable": False,
                            "bbox_xyxy": [10, 10, 40, 20],
                        }
                    ],
                }
            ]
        }
        results = [
            {
                "pipeline": "VLM",
                "model": "test-vlm",
                "filename": "image.jpg",
                "plates": ["ABX12"],
                "predicted": "ABX12",
                "elapsed_seconds": 1.0,
                "error": None,
            },
            {
                "pipeline": "YOLO + OCR",
                "model": "test-yolo-ocr",
                "filename": "image.jpg",
                "plates": ["ABX12"],
                "predicted": "ABX12",
                "elapsed_seconds": 0.1,
                "detections": [
                    {
                        "xyxy": [10, 10, 40, 20],
                        "confidence": 0.9,
                    }
                ],
                "error": None,
            },
        ]

        summaries, per_image = evaluate_external_results(results, manifest)
        by_model = {row["model"]: row for row in summaries}

        self.assertEqual(by_model["test-vlm"]["known_character_recall"], 1.0)
        self.assertEqual(
            by_model["test-vlm"]["masked_pattern_compatible_rate"], 1.0
        )
        self.assertIsNone(
            by_model["test-vlm"]["localization_recall_iou50"]
        )
        self.assertEqual(
            by_model["test-yolo-ocr"]["localization_ap50"], 1.0
        )
        self.assertEqual(
            by_model["test-yolo-ocr"]["localization_recall_iou50"], 1.0
        )
        self.assertEqual(len(per_image), 2)

        with tempfile.TemporaryDirectory() as directory:
            save_external_report(summaries, per_image, directory)
            output_dir = Path(directory)
            self.assertTrue(
                (output_dir / "external_validation_summary.json").is_file()
            )
            self.assertTrue(
                (output_dir / "external_validation_report.xlsx").is_file()
            )


if __name__ == "__main__":
    unittest.main()
