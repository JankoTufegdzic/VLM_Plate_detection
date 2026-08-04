"""External-dataset metrics shared by VLM and YOLO-plus-OCR outputs."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from src.evaluator import evaluate
from src.utils import (
    count_plates,
    format_approach_name,
    normalize_registration_text,
)


SUMMARY_FIELDS = [
    "model",
    "pipeline",
    "n_images",
    "ground_truth_plate_count",
    "fully_readable_plate_count",
    "masked_plate_count",
    "plate_count_accuracy",
    "mean_plate_count_error",
    "exact_match",
    "mean_cer",
    "known_character_recall",
    "masked_pattern_compatible_rate",
    "localization_precision_iou50",
    "localization_recall_iou50",
    "localization_f1_iou50",
    "localization_ap50",
    "mean_matched_iou",
    "mean_elapsed_seconds",
    "p95_elapsed_seconds",
    "n_errors",
    "text_metric_note",
    "localization_metric_note",
]


def _load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _lcs_length(left: str, right: str) -> int:
    previous = [0] * (len(right) + 1)
    for left_character in left:
        current = [0]
        for index, right_character in enumerate(right, start=1):
            if left_character == right_character:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(current[-1], previous[index]))
        previous = current
    return previous[-1]


def _pattern_compatible(pattern: str, prediction: str) -> bool:
    prediction = normalize_registration_text(prediction)
    return len(pattern) == len(prediction) and all(
        expected == "*" or expected == observed
        for expected, observed in zip(pattern, prediction)
    )


def _maximum_assignment_score(
    expected: list[dict[str, Any]],
    predicted: list[str],
    score: Callable[[dict[str, Any], str], int],
) -> int:
    """Maximize a one-to-one expected/predicted plate score."""

    @lru_cache(maxsize=None)
    def solve(expected_index: int, used_mask: int) -> int:
        if expected_index >= len(expected):
            return 0
        best = solve(expected_index + 1, used_mask)
        for predicted_index, prediction in enumerate(predicted):
            if used_mask & (1 << predicted_index):
                continue
            best = max(
                best,
                score(expected[expected_index], prediction)
                + solve(
                    expected_index + 1,
                    used_mask | (1 << predicted_index),
                ),
            )
        return best

    return solve(0, 0)


def _predicted_plates(row: dict[str, Any]) -> list[str]:
    if row.get("error"):
        return []
    plates = row.get("plates")
    if isinstance(plates, list):
        return [
            normalized
            for value in plates
            if value is not None
            and (normalized := normalize_registration_text(str(value)))
        ]
    return []


def _iou(left: list[float], right: list[float]) -> float:
    intersection_width = max(
        0.0, min(left[2], right[2]) - max(left[0], right[0])
    )
    intersection_height = max(
        0.0, min(left[3], right[3]) - max(left[1], right[1])
    )
    intersection = intersection_width * intersection_height
    left_area = max(0.0, left[2] - left[0]) * max(
        0.0, left[3] - left[1]
    )
    right_area = max(0.0, right[2] - right[0]) * max(
        0.0, right[3] - right[1]
    )
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def _average_precision(
    true_positive_flags: list[int],
    false_positive_flags: list[int],
    ground_truth_count: int,
) -> float | None:
    if ground_truth_count == 0:
        return None
    cumulative_tp: list[int] = []
    cumulative_fp: list[int] = []
    tp_total = 0
    fp_total = 0
    for tp, fp in zip(true_positive_flags, false_positive_flags):
        tp_total += tp
        fp_total += fp
        cumulative_tp.append(tp_total)
        cumulative_fp.append(fp_total)
    recalls = [0.0] + [
        value / ground_truth_count for value in cumulative_tp
    ] + [1.0]
    precisions = [1.0] + [
        tp / (tp + fp) if tp + fp else 0.0
        for tp, fp in zip(cumulative_tp, cumulative_fp)
    ] + [0.0]
    for index in range(len(precisions) - 2, -1, -1):
        precisions[index] = max(precisions[index], precisions[index + 1])
    area = 0.0
    for index in range(1, len(recalls)):
        if recalls[index] != recalls[index - 1]:
            area += (
                recalls[index] - recalls[index - 1]
            ) * precisions[index]
    return area


def _localization_metrics(
    rows: list[dict[str, Any]],
    records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if not rows or not any("detections" in row for row in rows):
        return {
            "localization_precision_iou50": None,
            "localization_recall_iou50": None,
            "localization_f1_iou50": None,
            "localization_ap50": None,
            "mean_matched_iou": None,
            "localization_metric_note": (
                "N/A: this VLM output schema returns plate count/text but "
                "not bounding boxes."
            ),
        }

    ground_truth_boxes = {
        filename: [
            [float(value) for value in plate["bbox_xyxy"]]
            for plate in record.get("plates") or []
        ]
        for filename, record in records.items()
    }
    predictions: list[tuple[float, str, list[float]]] = []
    for row in rows:
        if row.get("error"):
            continue
        for detection in row.get("detections") or []:
            box = detection.get("xyxy")
            if not isinstance(box, list) or len(box) != 4:
                continue
            predictions.append(
                (
                    float(detection.get("confidence") or 0.0),
                    row["filename"],
                    [float(value) for value in box],
                )
            )
    predictions.sort(key=lambda item: item[0], reverse=True)

    matched: dict[str, set[int]] = defaultdict(set)
    true_positive_flags: list[int] = []
    false_positive_flags: list[int] = []
    matched_ious: list[float] = []
    for _confidence, filename, predicted_box in predictions:
        candidates = [
            (index, _iou(predicted_box, expected_box))
            for index, expected_box in enumerate(
                ground_truth_boxes.get(filename, [])
            )
            if index not in matched[filename]
        ]
        best_index, best_iou = (
            max(candidates, key=lambda item: item[1])
            if candidates
            else (-1, 0.0)
        )
        if best_iou >= 0.5:
            matched[filename].add(best_index)
            true_positive_flags.append(1)
            false_positive_flags.append(0)
            matched_ious.append(best_iou)
        else:
            true_positive_flags.append(0)
            false_positive_flags.append(1)

    true_positives = sum(true_positive_flags)
    false_positives = sum(false_positive_flags)
    ground_truth_count = sum(len(boxes) for boxes in ground_truth_boxes.values())
    false_negatives = ground_truth_count - true_positives
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    recall = (
        true_positives / ground_truth_count if ground_truth_count else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    ap50 = _average_precision(
        true_positive_flags,
        false_positive_flags,
        ground_truth_count,
    )
    return {
        "localization_precision_iou50": round(precision, 4),
        "localization_recall_iou50": round(recall, 4),
        "localization_f1_iou50": round(f1, 4),
        "localization_ap50": round(ap50, 4) if ap50 is not None else None,
        "mean_matched_iou": (
            round(sum(matched_ious) / len(matched_ious), 4)
            if matched_ious
            else None
        ),
        "localization_true_positives_iou50": true_positives,
        "localization_false_positives_iou50": false_positives,
        "localization_false_negatives_iou50": false_negatives,
        "localization_metric_note": (
            "One-class image-level AP/precision/recall using native plate "
            "boxes and an IoU threshold of 0.50."
        ),
    }


def evaluate_external_results(
    results: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return approach-level summaries and per-image external metrics."""
    records = {
        record["filename"]: record for record in manifest["records"]
    }
    ground_truth = {
        filename: record["ground_truth"]
        for filename, record in records.items()
    }
    common_summary = evaluate(results, ground_truth)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        model = format_approach_name(row["model"], row.get("method"))
        grouped[model].append(row)

    summary_rows: list[dict[str, Any]] = []
    per_image_rows: list[dict[str, Any]] = []
    for model, rows in sorted(grouped.items()):
        known_matches = 0
        known_total = 0
        compatible_matches = 0
        masked_total = 0
        full_total = 0
        pipeline_values = {
            str(row.get("pipeline") or "unknown") for row in rows
        }
        pipeline = (
            pipeline_values.pop()
            if len(pipeline_values) == 1
            else "mixed"
        )

        for row in rows:
            record = records[row["filename"]]
            expected_plates = record.get("plates") or []
            predicted = _predicted_plates(row)
            image_known_total = sum(
                len(str(plate.get("known_text") or ""))
                for plate in expected_plates
            )
            image_known_matches = _maximum_assignment_score(
                expected_plates,
                predicted,
                lambda plate, value: _lcs_length(
                    str(plate.get("known_text") or ""),
                    value,
                ),
            )
            masked_plates = [
                plate
                for plate in expected_plates
                if "*" in str(plate.get("text_pattern") or "")
            ]
            image_compatible = _maximum_assignment_score(
                masked_plates,
                predicted,
                lambda plate, value: int(
                    _pattern_compatible(
                        str(plate.get("text_pattern") or ""),
                        value,
                    )
                ),
            )
            known_total += image_known_total
            known_matches += image_known_matches
            masked_total += len(masked_plates)
            compatible_matches += image_compatible
            full_total += sum(
                bool(plate.get("is_fully_readable"))
                for plate in expected_plates
            )
            per_image_rows.append(
                {
                    "model": model,
                    "pipeline": pipeline,
                    "filename": row["filename"],
                    "expected_count": len(expected_plates),
                    "predicted_count": (
                        0
                        if row.get("error")
                        else count_plates(row.get("predicted") or "")
                    ),
                    "expected_patterns": ", ".join(
                        str(plate.get("text_pattern") or "")
                        for plate in expected_plates
                    ),
                    "predicted_plates": ", ".join(predicted),
                    "known_characters": image_known_total,
                    "matched_known_characters": image_known_matches,
                    "known_character_recall": (
                        round(image_known_matches / image_known_total, 4)
                        if image_known_total
                        else None
                    ),
                    "masked_patterns": len(masked_plates),
                    "compatible_masked_patterns": image_compatible,
                    "elapsed_seconds": row.get("elapsed_seconds"),
                    "error": row.get("error"),
                }
            )

        text_note = (
            "Full-string exact accuracy and CER use only plates with complete "
            "registration labels."
        )
        if full_total == 0:
            text_note = (
                "Full-string exact accuracy and CER are N/A because every "
                "registration is GDPR-masked. Known-character recall and "
                "masked-pattern compatibility are reported instead."
            )
        summary = {
            "model": model,
            "pipeline": pipeline,
            **common_summary[model],
            "fully_readable_plate_count": full_total,
            "masked_plate_count": masked_total,
            "known_character_count": known_total,
            "matched_known_character_count": known_matches,
            "known_character_recall": (
                round(known_matches / known_total, 4)
                if known_total
                else None
            ),
            "masked_pattern_compatible_count": compatible_matches,
            "masked_pattern_compatible_rate": (
                round(compatible_matches / masked_total, 4)
                if masked_total
                else None
            ),
            "text_metric_note": text_note,
            **_localization_metrics(rows, records),
        }
        summary_rows.append(summary)

    summary_rows.sort(
        key=lambda row: (
            row.get("plate_count_accuracy") or 0.0,
            row.get("known_character_recall") or 0.0,
            row.get("exact_match") or 0.0,
        ),
        reverse=True,
    )
    return summary_rows, per_image_rows


def save_external_report(
    summary_rows: list[dict[str, Any]],
    per_image_rows: list[dict[str, Any]],
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "external_validation_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary_rows, handle, ensure_ascii=False, indent=2)

    with (output_dir / "external_validation_summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=SUMMARY_FIELDS,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    workbook = Workbook()
    summary_sheet = workbook.active
    summary_sheet.title = "Summary"
    summary_sheet.append(SUMMARY_FIELDS)
    for row in summary_rows:
        summary_sheet.append([row.get(field) for field in SUMMARY_FIELDS])

    per_image_fields = [
        "model",
        "pipeline",
        "filename",
        "expected_count",
        "predicted_count",
        "expected_patterns",
        "predicted_plates",
        "known_characters",
        "matched_known_characters",
        "known_character_recall",
        "masked_patterns",
        "compatible_masked_patterns",
        "elapsed_seconds",
        "error",
    ]
    image_sheet = workbook.create_sheet("Per Image")
    image_sheet.append(per_image_fields)
    for row in per_image_rows:
        image_sheet.append([row.get(field) for field in per_image_fields])

    header_fill = PatternFill("solid", fgColor="1F4E78")
    for sheet in (summary_sheet, image_sheet):
        for cell in sheet[1]:
            cell.font = Font(color="FFFFFF", bold=True)
            cell.fill = header_fill
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
    workbook.save(output_dir / "external_validation_report.xlsx")

