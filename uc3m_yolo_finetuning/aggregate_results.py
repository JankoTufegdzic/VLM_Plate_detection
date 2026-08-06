#!/usr/bin/env python3
"""Aggregate available learning-curve evaluations and fixed VLM baselines."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent
os.environ.setdefault("MPLCONFIGDIR", str(SCRIPT_DIR / ".matplotlib"))


YOLO_FIELDS = [
    "training_images",
    "model",
    "plate_count_accuracy",
    "mean_plate_count_error",
    "fully_readable_plate_count",
    "masked_plate_count",
    "exact_match",
    "mean_cer",
    "readable_plate_recall",
    "known_character_count",
    "matched_known_character_count",
    "known_character_recall",
    "masked_pattern_compatible_count",
    "masked_pattern_compatible_rate",
    "detected_crop_count",
    "ocr_readable_output_count",
    "ocr_unreadable_output_count",
    "ocr_failure_count",
    "mean_ocr_confidence",
    "localization_precision_iou50",
    "localization_recall_iou50",
    "localization_f1_iou50",
    "localization_ap50",
    "mean_matched_iou",
    "mean_elapsed_seconds",
]
VLM_FIELDS = [
    "model",
    "pipeline",
    "plate_count_accuracy",
    "fully_readable_plate_count",
    "masked_plate_count",
    "exact_match",
    "mean_cer",
    "readable_plate_recall",
    "known_character_count",
    "matched_known_character_count",
    "known_character_recall",
    "masked_pattern_compatible_count",
    "masked_pattern_compatible_rate",
    "mean_elapsed_seconds",
]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR / "results")
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    aggregate_dir = output_root / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)

    yolo_rows: list[dict[str, Any]] = []
    evaluation_root = output_root / "evaluation"
    for run_dir in sorted(evaluation_root.glob("n*")) if evaluation_root.exists() else []:
        try:
            size = int(run_dir.name[1:])
        except ValueError:
            continue
        summary_path = (
            run_dir / "yolo_ocr" / "fastplateocr_cct_s_v2_global"
            / "external_evaluation" / "external_validation_summary.json"
        )
        if not summary_path.is_file():
            continue
        rows = load_json(summary_path)
        if not rows:
            continue
        ocr_summary_path = (
            run_dir / "yolo_ocr" / "fastplateocr_cct_s_v2_global"
            / "evaluation_summary.json"
        )
        ocr_summary = load_json(ocr_summary_path) if ocr_summary_path.is_file() else {}
        yolo_rows.append({"training_images": size, **rows[0], **{
            field: ocr_summary.get(field)
            for field in (
                "detected_crop_count",
                "ocr_readable_output_count",
                "ocr_unreadable_output_count",
                "ocr_failure_count",
                "mean_ocr_confidence",
            )
        }})
    yolo_rows.sort(key=lambda row: int(row["training_images"]))

    vlm_summary_path = (
        REPOSITORY_ROOT / "new_datasets_results_" / "uc3m_lp" / "comparison"
        / "external_validation_summary.json"
    )
    vlm_rows = [
        row for row in load_json(vlm_summary_path)
        if row.get("pipeline") == "VLM"
    ] if vlm_summary_path.is_file() else []

    write_csv(aggregate_dir / "yolo_learning_curve.csv", YOLO_FIELDS, yolo_rows)
    write_csv(aggregate_dir / "vlm_fixed_baselines.csv", VLM_FIELDS, vlm_rows)

    if yolo_rows:
        import matplotlib.pyplot as plt
        from openpyxl import Workbook

        x = [int(row["training_images"]) for row in yolo_rows]
        fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
        metrics = [
            ("plate_count_accuracy", "Plate-count accuracy"),
            ("known_character_recall", "Known-character recall"),
        ]
        colors = plt.cm.tab20.colors
        for axis, (field, title) in zip(axes, metrics):
            axis.plot(
                x,
                [float(row[field]) for row in yolo_rows],
                marker="o",
                linewidth=2.5,
                color="black",
                label="YOLO11x + FastPlateOCR",
            )
            for index, row in enumerate(vlm_rows):
                value = row.get(field)
                if value is None:
                    continue
                label = str(row["model"]).replace("VLM | ", "")
                axis.axhline(
                    float(value), linestyle="--", linewidth=1.0,
                    color=colors[index % len(colors)], alpha=0.75, label=label,
                )
            axis.set_title(title)
            axis.set_xlabel("UC3M labeled training images (0 = original checkpoint)")
            axis.set_ylabel(title)
            axis.set_ylim(0.45, 1.01)
            axis.grid(alpha=0.25)
        handles, labels = axes[1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=8)
        fig.savefig(aggregate_dir / "learning_curve_vs_all_vlms.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

        fig, axis = plt.subplots(figsize=(9, 6), constrained_layout=True)
        for field, title in (
            ("localization_precision_iou50", "Precision@0.50"),
            ("localization_recall_iou50", "Recall@0.50"),
            ("localization_f1_iou50", "F1@0.50"),
            ("localization_ap50", "AP50"),
        ):
            axis.plot(x, [float(row[field]) for row in yolo_rows], marker="o", label=title)
        axis.set_xlabel("UC3M labeled training images (0 = original checkpoint)")
        axis.set_ylabel("Localization metric")
        axis.set_ylim(0.5, 1.01)
        axis.grid(alpha=0.25)
        axis.legend()
        fig.savefig(aggregate_dir / "localization_learning_curve.png", dpi=180)
        plt.close(fig)

        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "YOLO learning curve"
        sheet.append(YOLO_FIELDS)
        for row in yolo_rows:
            sheet.append([row.get(field) for field in YOLO_FIELDS])
        vlm_sheet = workbook.create_sheet("Fixed VLM baselines")
        vlm_sheet.append(VLM_FIELDS)
        for row in vlm_rows:
            vlm_sheet.append([row.get(field) for field in VLM_FIELDS])
        workbook.save(aggregate_dir / "uc3m_yolo_learning_curve.xlsx")

    print(
        json.dumps(
            {
                "completed_yolo_sizes": [row["training_images"] for row in yolo_rows],
                "vlm_baselines": len(vlm_rows),
                "output": str(aggregate_dir),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
