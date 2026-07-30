"""Reports and visualizations for the YOLO11x -> OCR evaluation."""

from __future__ import annotations

import csv
import json
import math
import textwrap
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from PIL import Image, ImageDraw

from src.evaluator import (
    output_is_good,
    readable_plate_match_details,
    readable_plate_success_rate,
    readable_text_exact_match,
)
from src.excel_report import save_excel_report
from src.utils import count_plates, parse_plate_sequence
from src.yolo_report import _font, render_table_image


COMPARISON_COLUMNS = [
    "model",
    "good_output_rate",
    "exact_match",
    "mean_cer",
    "mean_readable_plate_success",
    "readable_plate_recall",
    "plate_count_accuracy",
    "mean_plate_count_error",
    "ground_truth_plate_count",
    "detected_plate_count",
    "matched_readable_plate_count",
    "readable_plate_count",
    "mean_elapsed_seconds",
    "median_elapsed_seconds",
    "p95_elapsed_seconds",
    "throughput_images_per_minute",
    "mean_ocr_seconds_per_detected_crop",
    "mean_ocr_confidence",
    "ocr_failure_count",
    "n_images",
    "n_errors",
]


def _write_csv(
    rows: list[dict[str, Any]],
    columns: list[str],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def _friendly(value: str) -> str:
    label = value.replace("_", " ").title()
    return (
        label.replace("Ocr", "OCR")
        .replace("Cer", "CER")
        .replace("Yolo", "YOLO")
    )


def per_image_rows(
    results: list[dict[str, Any]],
    ground_truth: dict[str, str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        reference = ground_truth[result["filename"]]
        readable_expected, expected_count = parse_plate_sequence(reference)
        predicted = result.get("predicted") or ""
        matched, missing = readable_plate_match_details(reference, predicted)
        success = readable_plate_success_rate(reference, predicted)
        text_exact = readable_text_exact_match(reference, predicted)
        ocr_predictions = result.get("ocr_predictions") or []
        rows.append(
            {
                "model": result["model"],
                "filename": result["filename"],
                "output_quality": (
                    "GOOD"
                    if not result.get("error")
                    and output_is_good(reference, predicted)
                    else "NOT GOOD"
                ),
                "expected_readable_plates": (
                    ", ".join(readable_expected) or None
                ),
                "expected_unreadable_plates": (
                    expected_count - len(readable_expected)
                ),
                "expected_total_plates": expected_count,
                "predicted_plates": ", ".join(
                    value if value is not None else "<unreadable>"
                    for value in (result.get("plates") or [])
                )
                or None,
                "predicted_encoded": predicted,
                "detected_total_plates": count_plates(predicted),
                "matched_readable_plates": ", ".join(matched) or None,
                "missing_readable_plates": ", ".join(missing) or None,
                "readable_plate_success": success,
                "text_exact_match": text_exact,
                "plate_count_match": count_plates(predicted) == expected_count,
                "detector_seconds": result.get("detector_elapsed_seconds"),
                "ocr_seconds": result.get("ocr_elapsed_seconds"),
                "end_to_end_seconds": result.get("elapsed_seconds"),
                "mean_ocr_confidence": _mean(
                    [
                        item.get("confidence")
                        for item in ocr_predictions
                        if item.get("confidence") is not None
                    ]
                ),
                "ocr_failures": sum(
                    bool(item.get("error")) for item in ocr_predictions
                ),
                "annotated_image": result.get("annotated_image"),
                "error": result.get("error"),
            }
        )
    return rows


def crop_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        for index, (detection, prediction) in enumerate(
            zip(
                result.get("detections") or [],
                result.get("ocr_predictions") or [],
            ),
            start=1,
        ):
            rows.append(
                {
                    "model": result["model"],
                    "filename": result["filename"],
                    "detection_index": index,
                    "crop_path": prediction.get("crop_path"),
                    "prediction": prediction.get("text"),
                    "raw_text": prediction.get("raw_text"),
                    "ocr_confidence": prediction.get("confidence"),
                    "ocr_error": prediction.get("error"),
                    "detection_confidence": detection.get("confidence"),
                    "x1": detection["xyxy"][0],
                    "y1": detection["xyxy"][1],
                    "x2": detection["xyxy"][2],
                    "y2": detection["xyxy"][3],
                }
            )
    return rows


def save_model_report(
    model_dir: str | Path,
    results: list[dict[str, Any]],
    summary: dict[str, Any],
    ground_truth: dict[str, str],
    *,
    table_rows_per_page: int = 40,
) -> None:
    model_dir = Path(model_dir)
    tables_dir = model_dir / "tables"
    model_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    with (model_dir / "raw_results.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    with (model_dir / "evaluation_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    image_rows = per_image_rows(results, ground_truth)
    plate_rows = crop_rows(results)
    _write_csv(
        image_rows,
        list(image_rows[0]) if image_rows else [],
        model_dir / "per_image_results.csv",
    )
    _write_csv(
        plate_rows,
        list(plate_rows[0]) if plate_rows else [],
        model_dir / "per_crop_results.csv",
    )
    save_excel_report(
        results,
        {summary["model"]: summary},
        ground_truth,
        model_dir / "plate_recognition_report.xlsx",
    )

    metric_keys = [
        "good_output_rate",
        "exact_match",
        "mean_cer",
        "mean_readable_plate_success",
        "readable_plate_recall",
        "plate_count_accuracy",
        "mean_plate_count_error",
        "ground_truth_plate_count",
        "detected_plate_count",
        "matched_readable_plate_count",
        "readable_plate_count",
        "mean_elapsed_seconds",
        "median_elapsed_seconds",
        "p95_elapsed_seconds",
        "throughput_images_per_minute",
        "mean_ocr_seconds_per_detected_crop",
        "mean_ocr_confidence",
        "ocr_failure_count",
        "n_images",
        "n_errors",
    ]
    render_table_image(
        ["Metric", "Value"],
        [[_friendly(key), summary.get(key)] for key in metric_keys],
        tables_dir / "metrics_table.png",
        title=f"{summary['model']} - metrics",
        character_widths=[42, 24],
    )

    page_size = max(1, int(table_rows_per_page))
    for start in range(0, len(image_rows), page_size):
        page = image_rows[start : start + page_size]
        page_number = start // page_size + 1
        render_table_image(
            [
                "Filename",
                "Expected text",
                "Predicted text",
                "Readable success",
                "Count match",
                "End-to-end (s)",
                "Quality",
            ],
            [
                [
                    row["filename"],
                    row["expected_readable_plates"],
                    row["predicted_plates"],
                    row["readable_plate_success"],
                    row["plate_count_match"],
                    row["end_to_end_seconds"],
                    row["output_quality"],
                ]
                for row in page
            ],
            tables_dir / f"per_image_results_{page_number:03d}.png",
            title=(
                f"{summary['model']} - per-image results "
                f"{start + 1}-{start + len(page)}"
            ),
            character_widths=[32, 24, 24, 15, 11, 14, 11],
        )


def save_comparison_reports(
    results_dir: str | Path,
    results: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    ground_truth: dict[str, str],
) -> None:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "model_comparison.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summaries, handle, ensure_ascii=False, indent=2)
    _write_csv(
        summaries,
        COMPARISON_COLUMNS,
        results_dir / "model_comparison.csv",
    )
    save_excel_report(
        results,
        {summary["model"]: summary for summary in summaries},
        ground_truth,
        results_dir / "model_comparison.xlsx",
    )
    visible_columns = [
        ("model", "Model"),
        ("good_output_rate", "Good output"),
        ("exact_match", "Text exact"),
        ("mean_cer", "Mean CER"),
        ("readable_plate_recall", "Plate recall"),
        ("plate_count_accuracy", "Count accuracy"),
        ("mean_elapsed_seconds", "Mean time (s)"),
        ("mean_ocr_confidence", "OCR confidence"),
        ("ocr_failure_count", "OCR failures"),
    ]
    render_table_image(
        [label for _key, label in visible_columns],
        [
            [summary.get(key) for key, _label in visible_columns]
            for summary in summaries
        ],
        results_dir / "model_comparison.png",
        title="YOLO11x + OCR model comparison",
        character_widths=[34, 12, 11, 10, 12, 13, 13, 14, 11],
    )


def save_cross_pipeline_comparison(
    output_dir: str | Path,
    ocr_summaries: list[dict[str, Any]],
    vlm_summary_path: str | Path,
) -> None:
    """Save a concise VLM-vs-YOLO+OCR comparison in common metric columns."""
    output_dir = Path(output_dir)
    vlm_summary_path = Path(vlm_summary_path)
    rows: list[dict[str, Any]] = []
    if vlm_summary_path.is_file():
        with vlm_summary_path.open("r", encoding="utf-8") as handle:
            vlm_summaries = json.load(handle)
        for name, summary in vlm_summaries.items():
            rows.append(
                {
                    "pipeline": "VLM",
                    "model": name,
                    **{
                        key: summary.get(key)
                        for key in COMPARISON_COLUMNS
                        if key != "model"
                    },
                }
            )
    for summary in ocr_summaries:
        rows.append(
            {
                "pipeline": "YOLO11x + OCR",
                **{
                    key: summary.get(key)
                    for key in COMPARISON_COLUMNS
                },
            }
        )

    columns = ["pipeline", *COMPARISON_COLUMNS]
    with (output_dir / "vlm_vs_yolo_ocr_comparison.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)
    _write_csv(
        rows,
        columns,
        output_dir / "vlm_vs_yolo_ocr_comparison.csv",
    )
    _save_plain_workbook(
        rows,
        columns,
        output_dir / "vlm_vs_yolo_ocr_comparison.xlsx",
    )
    visible = [
        ("pipeline", "Pipeline"),
        ("model", "Model"),
        ("good_output_rate", "Good output"),
        ("exact_match", "Text exact"),
        ("mean_cer", "Mean CER"),
        ("readable_plate_recall", "Plate recall"),
        ("plate_count_accuracy", "Count accuracy"),
        ("mean_elapsed_seconds", "Mean time (s)"),
    ]
    render_table_image(
        [label for _key, label in visible],
        [[row.get(key) for key, _label in visible] for row in rows],
        output_dir / "vlm_vs_yolo_ocr_comparison.png",
        title="VLM vs YOLO11x + OCR - common evaluation metrics",
        character_widths=[14, 34, 12, 11, 10, 12, 13, 13],
    )


def annotate_image(
    image_path: str | Path,
    result: dict[str, Any],
    reference: str,
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    width, height = image.size
    scale = max(1.0, min(width, height) / 700)
    title_font = _font(max(16, int(22 * scale)), bold=True)
    body_font = _font(max(13, int(16 * scale)))
    label_font = _font(max(12, int(15 * scale)), bold=True)
    padding = max(8, int(10 * scale))
    header_height = max(112, int(126 * scale))
    predicted = result.get("predicted") or "NONE"
    is_good = output_is_good(reference, predicted)
    status_color = "#167C3A" if is_good else "#B42318"

    canvas = Image.new("RGB", (width, height + header_height), "white")
    canvas.paste(image, (0, header_height))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, width, header_height), fill="#F3F6FA")
    draw.rectangle((0, 0, max(8, int(12 * scale)), header_height), fill=status_color)
    draw.text(
        (padding * 2, padding),
        result["model"],
        fill="#102A43",
        font=title_font,
    )
    lines = [
        f"Expected: {reference or 'NONE'}",
        f"Predicted: {predicted}",
        (
            f"Detections: {len(result.get('detections') or [])}  "
            f"Detector: {result.get('detector_elapsed_seconds', 0):.3f}s  "
            f"OCR: {result.get('ocr_elapsed_seconds', 0):.3f}s  "
            f"Status: {'GOOD' if is_good else 'NOT GOOD'}"
        ),
    ]
    y = padding + max(28, int(31 * scale))
    for line in lines:
        clipped = textwrap.shorten(line, width=145, placeholder="...")
        draw.text((padding * 2, y), clipped, fill=status_color, font=body_font)
        y += max(23, int(25 * scale))

    line_width = max(2, int(4 * scale))
    predictions = result.get("ocr_predictions") or []
    for index, detection in enumerate(result.get("detections") or [], start=1):
        x1, y1, x2, y2 = [
            int(round(value)) for value in detection["xyxy"]
        ]
        y1 += header_height
        y2 += header_height
        prediction = predictions[index - 1] if index <= len(predictions) else {}
        text = prediction.get("text") or "<unreadable>"
        confidence = prediction.get("confidence")
        confidence_text = (
            f" {confidence:.2f}" if confidence is not None else ""
        )
        color = "#00D26A" if prediction.get("text") else "#FFB020"
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        label = (
            f"{index}. {text}{confidence_text} "
            f"(det {detection['confidence']:.2f})"
        )
        bounds = draw.textbbox((0, 0), label, font=label_font)
        label_width = bounds[2] - bounds[0] + padding
        label_height = bounds[3] - bounds[1] + padding // 2
        label_y = max(header_height, y1 - label_height)
        draw.rectangle(
            (x1, label_y, min(width, x1 + label_width), label_y + label_height),
            fill=color,
        )
        draw.text(
            (x1 + padding // 2, label_y + 1),
            label,
            fill="#061A11",
            font=label_font,
        )
    canvas.save(output_path, "JPEG", quality=90, optimize=True)


def render_crop_contact_sheets(
    results: list[dict[str, Any]],
    results_root: str | Path,
    output_dir: str | Path,
    *,
    crops_per_page: int = 30,
) -> None:
    """Create pages that show the exact OCR crop and its prediction."""
    entries: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for result in results:
        for detection, prediction in zip(
            result.get("detections") or [],
            result.get("ocr_predictions") or [],
        ):
            entries.append((result, detection, prediction))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_root = Path(results_root)
    page_size = max(1, int(crops_per_page))
    for start in range(0, len(entries), page_size):
        page = entries[start : start + page_size]
        columns = 3
        rows = math.ceil(len(page) / columns)
        cell_width = 520
        cell_height = 185
        title_height = 58
        canvas = Image.new(
            "RGB",
            (cell_width * columns, title_height + cell_height * rows),
            "white",
        )
        draw = ImageDraw.Draw(canvas)
        draw.rectangle(
            (0, 0, canvas.width, title_height), fill="#102A43"
        )
        draw.text(
            (18, 13),
            (
                f"OCR crop outputs {start + 1}-"
                f"{start + len(page)}"
            ),
            fill="white",
            font=_font(25, bold=True),
        )
        for index, (result, detection, prediction) in enumerate(page):
            column = index % columns
            row = index // columns
            x0 = column * cell_width
            y0 = title_height + row * cell_height
            fill = "#FFFFFF" if row % 2 == 0 else "#F0F4F8"
            draw.rectangle(
                (x0, y0, x0 + cell_width, y0 + cell_height),
                fill=fill,
                outline="#BCCCDC",
            )
            crop_path = results_root / prediction["crop_path"]
            try:
                with Image.open(crop_path) as source:
                    crop = source.convert("RGB")
                scale = min(480 / crop.width, 92 / crop.height)
                crop = crop.resize(
                    (
                        max(1, round(crop.width * scale)),
                        max(1, round(crop.height * scale)),
                    ),
                    Image.Resampling.LANCZOS,
                )
                image_x = x0 + (cell_width - crop.width) // 2
                canvas.paste(crop, (image_x, y0 + 8))
            except Exception:
                pass
            confidence = prediction.get("confidence")
            conf_text = (
                f"{confidence:.3f}" if confidence is not None else "N/A"
            )
            label = (
                f"{result['filename']}  plate "
                f"{prediction['detection_index']}  "
                f"det={detection['confidence']:.3f}\n"
                f"OCR: {prediction.get('text') or '<unreadable>'}  "
                f"confidence={conf_text}"
            )
            draw.multiline_text(
                (x0 + 12, y0 + 108),
                label,
                fill="#102A43",
                font=_font(15, bold=False),
                spacing=3,
            )
        page_number = start // page_size + 1
        canvas.save(
            output_dir / f"crop_outputs_{page_number:03d}.png",
            "PNG",
            optimize=True,
        )


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _save_plain_workbook(
    rows: list[dict[str, Any]],
    columns: list[str],
    output_path: Path,
) -> None:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Comparison"
    worksheet.append([_friendly(column) for column in columns])
    header_fill = PatternFill("solid", fgColor="1F4E78")
    for cell in worksheet[1]:
        cell.fill = header_fill
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center")
    for row in rows:
        worksheet.append([row.get(column) for column in columns])
    worksheet.freeze_panes = "C2"
    worksheet.auto_filter.ref = worksheet.dimensions
    for cells in worksheet.columns:
        letter = get_column_letter(cells[0].column)
        max_width = max(
            len(str(cell.value)) if cell.value is not None else 0
            for cell in cells
        )
        worksheet.column_dimensions[letter].width = min(
            max(12, max_width + 2), 44
        )
    workbook.save(output_path)
