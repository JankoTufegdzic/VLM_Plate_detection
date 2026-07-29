"""Human-readable YOLO reports: annotated images, tables, CSV, and Excel."""

from __future__ import annotations

import csv
import json
import textwrap
from pathlib import Path
from typing import Any, Iterable, Sequence

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from PIL import Image, ImageDraw, ImageFont

from src.utils import count_plates, parse_plate_sequence


SUMMARY_COLUMN_KEYS = [
    "model",
    "plate_specific",
    "n_images",
    "good_output_count",
    "not_good_output_count",
    "good_output_rate",
    "plate_count_accuracy",
    "mean_plate_count_error",
    "std_plate_count_error",
    "mean_plate_count_bias",
    "std_plate_count_bias",
    "mean_detected_plates_per_image",
    "std_detected_plates_per_image",
    "ground_truth_plate_count",
    "detected_plate_count",
    "plate_count_difference",
    "excess_detection_count",
    "missed_detection_count_estimate",
    "mean_detection_confidence",
    "std_detection_confidence",
    "total_elapsed_seconds",
    "mean_elapsed_seconds",
    "std_elapsed_seconds",
    "median_elapsed_seconds",
    "p95_elapsed_seconds",
    "throughput_images_per_minute",
    "n_errors",
    "error_rate",
    "exact_match",
    "mean_cer",
    "readable_plate_recall",
    "map50",
    "map50_95",
]


PER_IMAGE_COLUMNS = [
    "model",
    "filename",
    "expected_readable_plates",
    "expected_unreadable_plates",
    "expected_plate_count",
    "detected_plate_count",
    "count_match",
    "count_error",
    "count_bias",
    "mean_confidence",
    "raw_detection_count",
    "elapsed_seconds",
    "preprocess_ms",
    "inference_ms",
    "postprocess_ms",
    "target_classes",
    "annotated_image",
    "error",
]


DETECTION_COLUMNS = [
    "model",
    "filename",
    "detection_index",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "width",
    "height",
    "box_area_ratio",
]


def _font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"]
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _format_value(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, (list, tuple)):
        return ", ".join(_format_value(item) for item in value)
    return str(value)


def _friendly_metric_name(key: str) -> str:
    label = key.replace("_", " ").title()
    replacements = {
        "Cer": "CER",
        "Gt": "GT",
        "Map50 95": "mAP50-95",
        "Map50": "mAP50",
        "Ocr": "OCR",
        "Yolo": "YOLO",
    }
    for original, replacement in replacements.items():
        label = label.replace(original, replacement)
    return label


def annotate_image(
    image_path: str | Path,
    detections: list[dict[str, Any]],
    output_path: str | Path,
    *,
    model_name: str,
    expected_count: int,
    elapsed_seconds: float | None,
    class_note: str | None,
    jpeg_quality: int = 90,
) -> None:
    """Save a detection image with boxes and a compact result-table header."""
    image_path = Path(image_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    width, height = image.size
    scale = max(1.0, min(width, height) / 700)
    title_font = _font(max(16, int(22 * scale)), bold=True)
    body_font = _font(max(13, int(17 * scale)))
    label_font = _font(max(12, int(15 * scale)), bold=True)
    padding = max(8, int(10 * scale))
    header_height = max(82, int(92 * scale))
    detected_count = len(detections)
    matched = detected_count == expected_count

    canvas = Image.new("RGB", (width, height + header_height), "white")
    canvas.paste(image, (0, header_height))
    draw = ImageDraw.Draw(canvas)
    status_color = "#167C3A" if matched else "#B42318"
    draw.rectangle((0, 0, width, header_height), fill="#F3F6FA")
    draw.rectangle((0, 0, max(8, int(12 * scale)), header_height), fill=status_color)
    draw.text(
        (padding * 2, padding),
        model_name,
        fill="#102A43",
        font=title_font,
    )
    elapsed_text = (
        f"{elapsed_seconds:.3f} s" if elapsed_seconds is not None else "N/A"
    )
    status = "MATCH" if matched else "DIFFERENT"
    second_line = (
        f"Expected plates: {expected_count}    "
        f"Detected plates: {detected_count}    "
        f"Count: {status}    Inference: {elapsed_text}"
    )
    draw.text(
        (padding * 2, padding + max(27, int(30 * scale))),
        second_line,
        fill=status_color,
        font=body_font,
    )
    if class_note:
        draw.text(
            (padding * 2, header_height - max(23, int(25 * scale))),
            class_note,
            fill="#52606D",
            font=body_font,
        )

    line_width = max(2, int(4 * scale))
    for index, detection in enumerate(detections, start=1):
        x1, y1, x2, y2 = [
            int(round(value)) for value in detection["xyxy"]
        ]
        y1 += header_height
        y2 += header_height
        color = "#00D26A"
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        label = (
            f"{index}. {detection['class_name']} "
            f"{detection['confidence']:.2f}"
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

    canvas.save(
        output_path,
        format="JPEG",
        quality=jpeg_quality,
        optimize=True,
    )


def _wrapped_lines(value: Any, width: int) -> list[str]:
    text = _format_value(value)
    return textwrap.wrap(
        text,
        width=max(5, width),
        break_long_words=True,
        break_on_hyphens=False,
    ) or [""]


def render_table_image(
    headers: Sequence[str],
    rows: Iterable[Sequence[Any]],
    output_path: str | Path,
    *,
    title: str,
    character_widths: Sequence[int] | None = None,
) -> None:
    """Render a readable PNG table without requiring spreadsheet software."""
    rows = [list(row) for row in rows]
    if character_widths is None:
        character_widths = [
            min(
                34,
                max(
                    10,
                    len(str(header)),
                    *(
                        len(_format_value(row[index]))
                        for row in rows[:100]
                        if index < len(row)
                    ),
                ),
            )
            for index, header in enumerate(headers)
        ]
    if len(character_widths) != len(headers):
        raise ValueError("character_widths must match the number of headers")

    title_font = _font(28, bold=True)
    header_font = _font(17, bold=True)
    body_font = _font(16)
    char_pixels = 9
    padding_x = 12
    padding_y = 8
    line_height = 21
    column_pixels = [
        max(110, width * char_pixels + padding_x * 2)
        for width in character_widths
    ]
    wrapped_headers = [
        _wrapped_lines(header, width)
        for header, width in zip(headers, character_widths)
    ]
    wrapped_rows = [
        [
            _wrapped_lines(value, width)
            for value, width in zip(row, character_widths)
        ]
        for row in rows
    ]
    header_height = (
        max(len(lines) for lines in wrapped_headers) * line_height
        + padding_y * 2
    )
    row_heights = [
        max(len(lines) for lines in row) * line_height + padding_y * 2
        for row in wrapped_rows
    ]
    title_height = 64
    width = sum(column_pixels) + 2
    height = title_height + header_height + sum(row_heights) + 2
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, title_height), fill="#102A43")
    draw.text((18, 14), title, fill="white", font=title_font)

    x = 1
    y = title_height
    for column_width, lines in zip(column_pixels, wrapped_headers):
        draw.rectangle(
            (x, y, x + column_width, y + header_height),
            fill="#1F4E78",
            outline="#D9E2EC",
        )
        draw.multiline_text(
            (x + padding_x, y + padding_y),
            "\n".join(lines),
            fill="white",
            font=header_font,
            spacing=2,
        )
        x += column_width

    y += header_height
    for row_index, (row, row_height) in enumerate(
        zip(wrapped_rows, row_heights)
    ):
        fill = "#FFFFFF" if row_index % 2 == 0 else "#F0F4F8"
        x = 1
        for column_width, lines in zip(column_pixels, row):
            draw.rectangle(
                (x, y, x + column_width, y + row_height),
                fill=fill,
                outline="#BCCCDC",
            )
            draw.multiline_text(
                (x + padding_x, y + padding_y),
                "\n".join(lines),
                fill="#102A43",
                font=body_font,
                spacing=2,
            )
            x += column_width
        y += row_height

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG", optimize=True)


def result_to_per_image_row(
    result: dict[str, Any],
    ground_truth: dict[str, str],
) -> dict[str, Any]:
    """Flatten one raw result for tabular reports."""
    reference = ground_truth[result["filename"]]
    readable, expected_count = parse_plate_sequence(reference)
    unreadable_count = expected_count - len(readable)
    detected_count = (
        0 if result.get("error") else int(result["detected_plate_count"])
    )
    confidences = [
        float(detection["confidence"])
        for detection in result.get("detections") or []
    ]
    mean_confidence = (
        sum(confidences) / len(confidences) if confidences else None
    )
    return {
        "model": result["model"],
        "filename": result["filename"],
        "expected_readable_plates": ", ".join(readable) or None,
        "expected_unreadable_plates": unreadable_count,
        "expected_plate_count": expected_count,
        "detected_plate_count": detected_count,
        "count_match": not result.get("error")
        and detected_count == expected_count,
        "count_error": abs(detected_count - expected_count),
        "count_bias": detected_count - expected_count,
        "mean_confidence": mean_confidence,
        "raw_detection_count": result.get("raw_detection_count"),
        "elapsed_seconds": result.get("elapsed_seconds"),
        "preprocess_ms": result.get("speed_ms", {}).get("preprocess"),
        "inference_ms": result.get("speed_ms", {}).get("inference"),
        "postprocess_ms": result.get("speed_ms", {}).get("postprocess"),
        "target_classes": ", ".join(
            sorted(
                {
                    detection["class_name"]
                    for detection in result.get("detections") or []
                }
            )
        )
        or None,
        "annotated_image": result.get("annotated_image"),
        "error": result.get("error"),
    }


def detection_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten all retained license-plate boxes."""
    rows: list[dict[str, Any]] = []
    for result in results:
        for index, detection in enumerate(
            result.get("detections") or [], start=1
        ):
            x1, y1, x2, y2 = detection["xyxy"]
            rows.append(
                {
                    "model": result["model"],
                    "filename": result["filename"],
                    "detection_index": index,
                    "class_id": detection["class_id"],
                    "class_name": detection["class_name"],
                    "confidence": detection["confidence"],
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "width": x2 - x1,
                    "height": y2 - y1,
                    "box_area_ratio": detection["box_area_ratio"],
                }
            )
    return rows


def _write_csv(
    rows: list[dict[str, Any]],
    columns: list[str],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _style_worksheet(worksheet) -> None:
    fill = PatternFill("solid", fgColor="1F4E78")
    for cell in worksheet[1]:
        cell.fill = fill
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center")
    worksheet.freeze_panes = "B2"
    worksheet.auto_filter.ref = worksheet.dimensions
    for column in worksheet.columns:
        letter = get_column_letter(column[0].column)
        width = max(
            len(str(cell.value)) if cell.value is not None else 0
            for cell in column
        )
        worksheet.column_dimensions[letter].width = min(max(12, width + 2), 55)


def _append_rows_sheet(
    workbook: Workbook,
    title: str,
    columns: list[str],
    rows: list[dict[str, Any]],
) -> None:
    worksheet = workbook.create_sheet(title)
    worksheet.append([_friendly_metric_name(column) for column in columns])
    for row in rows:
        worksheet.append([row.get(column) for column in columns])
    _style_worksheet(worksheet)


def save_model_report(
    model_dir: str | Path,
    results: list[dict[str, Any]],
    summary: dict[str, Any],
    ground_truth: dict[str, str],
    model_metadata: dict[str, Any],
    *,
    per_image_table_rows: int,
) -> None:
    """Save all report formats for one model into its own directory."""
    model_dir = Path(model_dir)
    tables_dir = model_dir / "tables"
    model_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    per_image = [
        result_to_per_image_row(result, ground_truth) for result in results
    ]
    boxes = detection_rows(results)
    _write_csv(per_image, PER_IMAGE_COLUMNS, model_dir / "per_image_results.csv")
    _write_csv(boxes, DETECTION_COLUMNS, model_dir / "detections.csv")

    with (model_dir / "evaluation_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    workbook = Workbook()
    workbook.remove(workbook.active)
    summary_rows = [
        {
            "metric": _friendly_metric_name(key),
            "value": summary.get(key),
        }
        for key in SUMMARY_COLUMN_KEYS
        if key != "model"
    ]
    _append_rows_sheet(
        workbook, "Summary", ["metric", "value"], summary_rows
    )
    _append_rows_sheet(
        workbook, "Per Image", PER_IMAGE_COLUMNS, per_image
    )
    _append_rows_sheet(
        workbook, "Detections", DETECTION_COLUMNS, boxes
    )
    class_rows = [
        {"class_id": index, "class_name": name}
        for index, name in sorted(model_metadata["class_names"].items())
    ]
    _append_rows_sheet(
        workbook, "Class Mapping", ["class_id", "class_name"], class_rows
    )
    notes = [
        {
            "topic": "OCR metrics",
            "explanation": summary["text_metrics_status"],
        },
        {
            "topic": "Localization metrics",
            "explanation": summary["localization_metrics_status"],
        },
        {
            "topic": "Good output",
            "explanation": summary["good_output_definition"],
        },
        {
            "topic": "Plate class selection",
            "explanation": model_metadata["plate_class_note"],
        },
    ]
    _append_rows_sheet(
        workbook, "Notes", ["topic", "explanation"], notes
    )
    workbook.save(model_dir / "yolo_detection_report.xlsx")

    metric_keys = [
        "plate_count_accuracy",
        "mean_plate_count_error",
        "mean_plate_count_bias",
        "ground_truth_plate_count",
        "detected_plate_count",
        "plate_count_difference",
        "mean_detection_confidence",
        "mean_elapsed_seconds",
        "median_elapsed_seconds",
        "p95_elapsed_seconds",
        "throughput_images_per_minute",
        "error_rate",
        "exact_match",
        "mean_cer",
        "map50",
        "map50_95",
    ]
    metric_rows = [
        [_friendly_metric_name(key), summary.get(key)]
        for key in metric_keys
    ]
    render_table_image(
        ["Metric", "Value"],
        metric_rows,
        tables_dir / "metrics_table.png",
        title=f"{summary['model']} — metrics",
        character_widths=[38, 24],
    )

    page_size = max(1, per_image_table_rows)
    for start in range(0, len(per_image), page_size):
        page = per_image[start : start + page_size]
        page_number = start // page_size + 1
        table_rows = [
            [
                row["filename"],
                row["expected_plate_count"],
                row["detected_plate_count"],
                row["count_match"],
                row["mean_confidence"],
                row["elapsed_seconds"],
                row["error"],
            ]
            for row in page
        ]
        render_table_image(
            [
                "Filename",
                "Expected",
                "Detected",
                "Match",
                "Mean confidence",
                "Time (s)",
                "Error",
            ],
            table_rows,
            tables_dir / f"per_image_results_{page_number:03d}.png",
            title=(
                f"{summary['model']} — per-image results "
                f"{start + 1}-{start + len(page)}"
            ),
            character_widths=[32, 10, 10, 9, 14, 10, 28],
        )


def save_comparison_reports(
    results_dir: str | Path,
    summaries: list[dict[str, Any]],
) -> None:
    """Save cross-model JSON/CSV/XLSX and a PNG comparison table."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "model_comparison.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summaries, handle, ensure_ascii=False, indent=2)
    _write_csv(
        summaries,
        SUMMARY_COLUMN_KEYS,
        results_dir / "model_comparison.csv",
    )

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Model Comparison"
    worksheet.append(
        [_friendly_metric_name(column) for column in SUMMARY_COLUMN_KEYS]
    )
    for summary in summaries:
        worksheet.append([summary.get(key) for key in SUMMARY_COLUMN_KEYS])
    _style_worksheet(worksheet)
    workbook.save(results_dir / "model_comparison.xlsx")

    columns = [
        ("model", "Model"),
        ("plate_count_accuracy", "Count accuracy"),
        ("mean_plate_count_error", "Count MAE"),
        ("mean_plate_count_bias", "Count bias"),
        ("ground_truth_plate_count", "GT plates"),
        ("detected_plate_count", "Detected"),
        ("mean_detection_confidence", "Mean confidence"),
        ("mean_elapsed_seconds", "Mean time (s)"),
        ("p95_elapsed_seconds", "P95 time (s)"),
        ("n_errors", "Errors"),
    ]
    render_table_image(
        [label for _key, label in columns],
        [
            [summary.get(key) for key, _label in columns]
            for summary in summaries
        ],
        results_dir / "model_comparison.png",
        title="YOLO license-plate detection — model comparison",
        character_widths=[27, 14, 11, 11, 10, 10, 15, 13, 13, 8],
    )
