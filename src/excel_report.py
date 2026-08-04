"""Create a human-readable Excel report from detection results."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.evaluator import (
    character_edit_operations,
    closest_readable_plate_matches,
    output_is_good,
    readable_plate_match_details,
    readable_plate_success_rate,
    readable_text_exact_match,
)
from src.utils import (
    count_plates,
    format_approach_name,
    parse_plate_sequence,
)


SUMMARY_COLUMNS = [
    ("Model", "model"),
    ("Images", "n_images"),
    ("Good Outputs", "good_output_count"),
    ("Not Good Outputs", "not_good_output_count"),
    ("Good Output Rate", "good_output_rate"),
    ("Images With Readable Text", "n_text_images"),
    ("Text Exact Accuracy", "exact_match"),
    ("Mean CER", "mean_cer"),
    ("CER SD", "std_cer"),
    ("Mean Readable Success", "mean_readable_plate_success"),
    ("Readable Success SD", "std_readable_plate_success"),
    ("Readable Plate Recall", "readable_plate_recall"),
    ("Plate Count Accuracy", "plate_count_accuracy"),
    ("Mean Plate Count Error", "mean_plate_count_error"),
    ("Plate Count Error SD", "std_plate_count_error"),
    ("Mean Plate Count Bias", "mean_plate_count_bias"),
    ("Plate Count Bias SD", "std_plate_count_bias"),
    ("Mean Detected Plates/Image", "mean_detected_plates_per_image"),
    ("Detected Plates/Image SD", "std_detected_plates_per_image"),
    ("Expected Plates", "ground_truth_plate_count"),
    ("Detected Plates", "detected_plate_count"),
    ("Plate Count Difference", "plate_count_difference"),
    ("Stage 1 Output Success", "stage1_output_success_rate"),
    ("Stage 1 Count Accuracy", "stage1_count_accuracy"),
    ("Stage 1 Count MAE", "stage1_mean_count_error"),
    ("Stage 1 Count Bias", "stage1_mean_count_bias"),
    ("Stage 1 Overcount Rate", "stage1_overcount_rate"),
    ("Stage 1 Undercount Rate", "stage1_undercount_rate"),
    ("Count Consistency Rate", "count_consistency_rate"),
    ("Good | Stage 1 Correct", "good_rate_given_stage1_correct"),
    ("Good | Stage 1 Incorrect", "good_rate_given_stage1_incorrect"),
    ("Mean Stage 1 Time (s)", "mean_stage1_elapsed_seconds"),
    ("Mean Stage 2 Time (s)", "mean_stage2_elapsed_seconds"),
    ("Errors", "n_errors"),
    ("Error Rate", "error_rate"),
    ("Total Time (s)", "total_elapsed_seconds"),
    ("Mean Time (s)", "mean_elapsed_seconds"),
    ("Time SD (s)", "std_elapsed_seconds"),
    ("Median Time (s)", "median_elapsed_seconds"),
    ("P95 Time (s)", "p95_elapsed_seconds"),
    ("Throughput (images/min)", "throughput_images_per_minute"),
]

PERCENT_SUMMARY_KEYS = {
    "good_output_rate",
    "exact_match",
    "mean_readable_plate_success",
    "std_readable_plate_success",
    "readable_plate_recall",
    "plate_count_accuracy",
    "stage1_output_success_rate",
    "stage1_count_accuracy",
    "stage1_overcount_rate",
    "stage1_undercount_rate",
    "count_consistency_rate",
    "good_rate_given_stage1_correct",
    "good_rate_given_stage1_incorrect",
    "error_rate",
}


def _style_sheet(worksheet, freeze_cell: str, auto_filter: str) -> None:
    """Apply common formatting and practical column widths."""
    header_fill = PatternFill("solid", fgColor="1F4E78")
    for cell in worksheet[1]:
        cell.font = Font(color="FFFFFF", bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    worksheet.freeze_panes = freeze_cell
    worksheet.auto_filter.ref = auto_filter
    worksheet.row_dimensions[1].height = 30

    for column_cells in worksheet.columns:
        column_letter = get_column_letter(column_cells[0].column)
        maximum_length = max(
            len(str(cell.value)) if cell.value is not None else 0
            for cell in column_cells
        )
        worksheet.column_dimensions[column_letter].width = min(
            max(maximum_length + 2, 12),
            55,
        )


def _write_summary(workbook: Workbook, summary: dict[str, dict]) -> None:
    worksheet = workbook.active
    worksheet.title = "Summary"
    worksheet.append([heading for heading, _key in SUMMARY_COLUMNS])

    sorted_models = sorted(
        summary.items(),
        key=lambda item: (
            item[1].get("exact_match") is not None,
            item[1].get("exact_match") or 0.0,
            item[1].get("plate_count_accuracy") or 0.0,
        ),
        reverse=True,
    )
    for model, stats in sorted_models:
        worksheet.append(
            [
                model if key == "model" else stats.get(key)
                for _heading, key in SUMMARY_COLUMNS
            ]
        )

    for column_index, (_heading, key) in enumerate(SUMMARY_COLUMNS, start=1):
        if key in PERCENT_SUMMARY_KEYS:
            for row_index in range(2, worksheet.max_row + 1):
                worksheet.cell(row_index, column_index).number_format = "0.00%"

    _style_sheet(
        worksheet,
        freeze_cell="B2",
        auto_filter=worksheet.dimensions,
    )


def _write_statistics(workbook: Workbook, summary: dict[str, dict]) -> None:
    """Write research-ready per-image mean and sample-SD statistics."""
    worksheet = workbook.create_sheet("Statistics")
    worksheet.append(
        [
            "Model",
            "Metric",
            "N",
            "Mean",
            "Sample Standard Deviation",
            "Mean ± SD",
            "Unit / Definition",
        ]
    )

    metrics = [
        {
            "label": "Readable-plate success per image",
            "n_key": "n_text_images",
            "mean_key": "mean_readable_plate_success",
            "sd_key": "std_readable_plate_success",
            "percent": True,
            "decimals": 2,
            "definition": (
                "Exactly matched readable plates / expected readable plates"
            ),
        },
        {
            "label": "Character Error Rate per image",
            "n_key": "n_text_images",
            "mean_key": "mean_cer",
            "sd_key": "std_cer",
            "percent": False,
            "decimals": 4,
            "definition": "Levenshtein edits / expected characters",
        },
        {
            "label": "Detected plates per image",
            "n_key": "n_images",
            "mean_key": "mean_detected_plates_per_image",
            "sd_key": "std_detected_plates_per_image",
            "percent": False,
            "decimals": 3,
            "definition": "Number of plates returned by the model",
        },
        {
            "label": "Absolute plate-count error per image",
            "n_key": "n_images",
            "mean_key": "mean_plate_count_error",
            "sd_key": "std_plate_count_error",
            "percent": False,
            "decimals": 3,
            "definition": "|detected count - expected count|",
        },
        {
            "label": "Signed plate-count error per image",
            "n_key": "n_images",
            "mean_key": "mean_plate_count_bias",
            "sd_key": "std_plate_count_bias",
            "percent": False,
            "decimals": 3,
            "definition": "Detected count - expected count",
        },
        {
            "label": "Inference time per image",
            "n_key": "n_images",
            "mean_key": "mean_elapsed_seconds",
            "sd_key": "std_elapsed_seconds",
            "percent": False,
            "decimals": 3,
            "definition": "Seconds",
        },
    ]

    sorted_models = sorted(
        summary.items(),
        key=lambda item: item[1].get("good_output_rate") or 0.0,
        reverse=True,
    )
    for model, stats in sorted_models:
        for metric in metrics:
            mean_value = stats.get(metric["mean_key"])
            sd_value = stats.get(metric["sd_key"])
            if mean_value is None:
                combined = "N/A"
            elif sd_value is None:
                combined = f"{mean_value:.{metric['decimals']}f} ± N/A"
            elif metric["percent"]:
                combined = f"{mean_value:.2%} ± {sd_value:.2%}"
            else:
                combined = (
                    f"{mean_value:.{metric['decimals']}f} ± "
                    f"{sd_value:.{metric['decimals']}f}"
                )

            worksheet.append(
                [
                    model,
                    metric["label"],
                    stats.get(metric["n_key"]),
                    mean_value,
                    sd_value,
                    combined,
                    metric["definition"],
                ]
            )
            if metric["percent"]:
                worksheet.cell(worksheet.max_row, 4).number_format = "0.00%"
                worksheet.cell(worksheet.max_row, 5).number_format = "0.00%"

    _style_sheet(
        worksheet,
        freeze_cell="C2",
        auto_filter=worksheet.dimensions,
    )
    worksheet.column_dimensions["F"].width = 24
    worksheet.column_dimensions["G"].width = 55
    for row in worksheet.iter_rows(min_row=2):
        row[5].font = Font(bold=True)
        row[6].alignment = Alignment(wrap_text=True, vertical="top")

    worksheet.sheet_properties.pageSetUpPr.fitToPage = True
    worksheet.page_setup.fitToWidth = 1
    worksheet.page_setup.fitToHeight = 0


def _write_per_image(
    workbook: Workbook,
    results: list[dict],
    ground_truth: dict[str, str],
) -> None:
    worksheet = workbook.create_sheet("Per Image")
    headers = [
        "Model",
        "Filename",
        "Output Quality",
        "Expected Readable Plates",
        "Expected Unreadable Plates",
        "Expected Total Plates",
        "Detected Plates",
        "Detected Total Plates",
        "Correct Readable Plates",
        "Missing / Incorrect Readable Plates",
        "Correct / Expected Readable",
        "Readable Plate Success",
        "Text Exact Match",
        "Plate Count Match",
        "Time (s)",
        "Stage 1 Predicted Count",
        "Stage 1 Count Match",
        "Stage 1/Final Count Consistent",
        "Stage 1 Time (s)",
        "Stage 2 Time (s)",
        "Stage 1 Raw Output",
        "Raw Model Output",
        "Error",
    ]
    worksheet.append(headers)

    for result in results:
        filename = result["filename"]
        reference = ground_truth.get(filename, "NONE")
        readable_expected, expected_count = parse_plate_sequence(reference)
        unreadable_expected = expected_count - len(readable_expected)
        predicted = result.get("predicted") or ""
        detected_plates = result.get("plates")
        has_error = bool(result.get("error"))
        detected_count = 0 if has_error else count_plates(predicted)
        evaluated_prediction = "" if has_error else predicted
        text_match = readable_text_exact_match(
            reference,
            evaluated_prediction,
        )
        matched_plates, missing_plates = readable_plate_match_details(
            reference,
            evaluated_prediction,
        )
        success_rate = readable_plate_success_rate(
            reference,
            evaluated_prediction,
        )
        good_output = (
            not has_error and output_is_good(reference, evaluated_prediction)
        )
        stage1_count = result.get("stage1_plate_count")

        worksheet.append(
            [
                format_approach_name(
                    result["model"],
                    result.get("method"),
                ),
                filename,
                "GOOD" if good_output else "NOT GOOD",
                ", ".join(readable_expected) if readable_expected else None,
                unreadable_expected,
                expected_count,
                (
                    ", ".join(
                        plate if plate is not None else "<unreadable>"
                        for plate in detected_plates
                    )
                    if detected_plates
                    else None
                ),
                detected_count,
                ", ".join(matched_plates) if matched_plates else None,
                ", ".join(missing_plates) if missing_plates else None,
                f"{len(matched_plates)}/{len(readable_expected)}",
                "N/A" if success_rate is None else success_rate,
                "N/A" if text_match is None else ("Yes" if text_match else "No"),
                "Yes" if not has_error and detected_count == expected_count else "No",
                result.get("elapsed_seconds"),
                stage1_count,
                (
                    "N/A"
                    if stage1_count is None
                    else ("Yes" if stage1_count == expected_count else "No")
                ),
                (
                    "N/A"
                    if result.get("count_consistent") is None
                    else (
                        "Yes"
                        if result["count_consistent"]
                        else "No"
                    )
                ),
                result.get("stage1_elapsed_seconds"),
                result.get("stage2_elapsed_seconds"),
                result.get("stage1_raw_output"),
                result.get("raw_output"),
                result.get("error"),
            ]
        )

    _style_sheet(
        worksheet,
        freeze_cell="C2",
        auto_filter=worksheet.dimensions,
    )
    quality_fill = {
        "GOOD": PatternFill("solid", fgColor="C6EFCE"),
        "NOT GOOD": PatternFill("solid", fgColor="FFC7CE"),
    }
    for row in worksheet.iter_rows(min_row=2):
        row[2].fill = quality_fill[row[2].value]
        if isinstance(row[11].value, float):
            row[11].number_format = "0.00%"
        for cell in row[20:23]:
            cell.alignment = Alignment(wrap_text=True, vertical="top")


def _collect_plate_error_records(
    results: list[dict],
    ground_truth: dict[str, str],
) -> list[dict]:
    """Build character-level error records after closest-plate matching."""
    records: list[dict] = []

    for result in results:
        filename = result["filename"]
        reference = ground_truth.get(filename, "NONE")
        predicted = "" if result.get("error") else result.get("predicted") or ""

        for expected_plate, predicted_plate in closest_readable_plate_matches(
            reference,
            predicted,
        ):
            operations = character_edit_operations(
                expected_plate,
                predicted_plate or "",
            )
            errors = [
                operation
                for operation in operations
                if operation[0] != "match"
            ]
            if not errors:
                continue

            substitutions = [
                f"{expected}->{actual} (position {position})"
                for operation, expected, actual, position in errors
                if operation == "substitution"
            ]
            deletions = [
                f"{expected} (position {position})"
                for operation, expected, _actual, position in errors
                if operation == "deletion"
            ]
            insertions = [
                f"{actual} (before position {position})"
                for operation, _expected, actual, position in errors
                if operation == "insertion"
            ]
            differing_positions = (
                [
                    (
                        position,
                        expected_character,
                        predicted_character,
                    )
                    for position, (
                        expected_character,
                        predicted_character,
                    ) in enumerate(
                        zip(expected_plate, predicted_plate),
                        start=1,
                    )
                    if expected_character != predicted_character
                ]
                if predicted_plate is not None
                and len(expected_plate) == len(predicted_plate)
                else []
            )
            is_one_character_difference = len(differing_positions) == 1
            records.append(
                {
                    "model": format_approach_name(
                        result["model"],
                        result.get("method"),
                    ),
                    "filename": filename,
                    "expected": expected_plate,
                    "predicted": predicted_plate,
                    "edit_distance": len(errors),
                    "cer": len(errors) / len(expected_plate),
                    "substitutions": substitutions,
                    "deletions": deletions,
                    "insertions": insertions,
                    "single_substitution": (
                        is_one_character_difference
                        and len(errors) == 1
                        and errors[0][0] == "substitution"
                    ),
                    "different_position": (
                        differing_positions[0][0]
                        if is_one_character_difference
                        else None
                    ),
                    "expected_character": (
                        differing_positions[0][1]
                        if is_one_character_difference
                        else None
                    ),
                    "predicted_character": (
                        differing_positions[0][2]
                        if is_one_character_difference
                        else None
                    ),
                    "operations": errors,
                }
            )

    return records


def _write_plate_errors(workbook: Workbook, records: list[dict]) -> None:
    """Write every non-exact plate pairing and its character edits."""
    worksheet = workbook.create_sheet("Plate Errors")
    worksheet.append(
        [
            "Model",
            "Filename",
            "Expected Plate",
            "Closest Prediction",
            "Edit Distance",
            "CER",
            "Single Substitution Only",
            "Substitutions",
            "Deletions",
            "Insertions",
        ]
    )

    for record in sorted(
        records,
        key=lambda item: (
            item["edit_distance"],
            item["model"],
            item["filename"],
            item["expected"],
        ),
    ):
        worksheet.append(
            [
                record["model"],
                record["filename"],
                record["expected"],
                record["predicted"] or "<missed>",
                record["edit_distance"],
                record["cer"],
                "Yes" if record["single_substitution"] else "No",
                ", ".join(record["substitutions"]) or None,
                ", ".join(record["deletions"]) or None,
                ", ".join(record["insertions"]) or None,
            ]
        )

    _style_sheet(
        worksheet,
        freeze_cell="C2",
        auto_filter=worksheet.dimensions,
    )
    for row in worksheet.iter_rows(min_row=2):
        row[5].number_format = "0.00%"
        for cell in row[7:10]:
            cell.alignment = Alignment(wrap_text=True, vertical="top")


def _write_one_character_details(
    workbook: Workbook,
    records: list[dict],
) -> None:
    """Write only equal-length plates with one different character."""
    worksheet = workbook.create_sheet("1-Char Details")
    worksheet.append(
        [
            "Model",
            "Filename",
            "Ground Truth Plate",
            "Predicted Plate",
            "Plate Length",
            "Different Position",
            "GT Character",
            "Predicted Character",
            "Confusion",
        ]
    )

    eligible_records = [
        record for record in records if record["single_substitution"]
    ]
    for record in sorted(
        eligible_records,
        key=lambda item: (
            item["model"],
            item["filename"],
            item["expected"],
        ),
    ):
        worksheet.append(
            [
                record["model"],
                record["filename"],
                record["expected"],
                record["predicted"],
                len(record["expected"]),
                record["different_position"],
                record["expected_character"],
                record["predicted_character"],
                (
                    f"{record['expected_character']}"
                    f"->{record['predicted_character']}"
                ),
            ]
        )

    _style_sheet(
        worksheet,
        freeze_cell="C2",
        auto_filter=worksheet.dimensions,
    )


def _write_one_character_statistics(
    workbook: Workbook,
    records: list[dict],
) -> None:
    """
    Summarize high-confidence character confusions.

    Only plate pairs differing by exactly one substitution are included. This
    avoids interpreting arbitrary alignments from severely incorrect plate
    predictions as genuine character confusions.
    """
    worksheet = workbook.create_sheet("1-Char Statistics")
    worksheet.append(
        [
            "Scope",
            "Rank",
            "GT Character",
            "Predicted Character",
            "Confusion",
            "Character Type",
            "Occurrences",
            "All 1-Char Errors in Scope",
            "Percentage of Scope Errors",
            "Unique Ground-Truth Plates",
            "Examples",
        ]
    )

    counts: Counter[tuple[str, str, str]] = Counter()
    scope_totals: Counter[str] = Counter()
    examples: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    unique_plates: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for record in records:
        if not record["single_substitution"]:
            continue
        expected = record["expected_character"]
        predicted = record["predicted_character"]
        example = (
            f"{record['filename']}: "
            f"{record['expected']} -> {record['predicted']}"
        )
        for scope in ("ALL MODELS", record["model"]):
            key = (scope, expected, predicted)
            counts[key] += 1
            scope_totals[scope] += 1
            examples[key].append(example)
            unique_plates[key].add(record["expected"])

    sorted_keys = sorted(
        counts,
        key=lambda key: (
            key[0] != "ALL MODELS",
            key[0],
            -counts[key],
            key[1],
            key[2],
        ),
    )
    scope_ranks: Counter[str] = Counter()
    for scope, expected, predicted in sorted_keys:
        key = (scope, expected, predicted)
        scope_ranks[scope] += 1
        expected_type = "Letter" if expected.isalpha() else "Digit"
        predicted_type = "Letter" if predicted.isalpha() else "Digit"
        worksheet.append(
            [
                scope,
                scope_ranks[scope],
                expected,
                predicted,
                f"{expected}->{predicted}",
                f"{expected_type} -> {predicted_type}",
                counts[key],
                scope_totals[scope],
                counts[key] / scope_totals[scope],
                len(unique_plates[key]),
                "; ".join(examples[key]),
            ]
        )

    _style_sheet(
        worksheet,
        freeze_cell="B2",
        auto_filter=worksheet.dimensions,
    )
    worksheet.column_dimensions["K"].width = 55
    for row in worksheet.iter_rows(min_row=2):
        row[8].number_format = "0.00%"
        row[10].alignment = Alignment(wrap_text=True, vertical="top")


def save_excel_report(
    results: list[dict],
    summary: dict[str, dict],
    ground_truth: dict[str, str],
    output_path: str | Path,
) -> None:
    """Save summary and per-image results as an .xlsx workbook."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    workbook = Workbook()
    _write_summary(workbook, summary)
    _write_statistics(workbook, summary)
    _write_per_image(workbook, results, ground_truth)
    error_records = _collect_plate_error_records(results, ground_truth)
    _write_plate_errors(workbook, error_records)
    _write_one_character_details(workbook, error_records)
    _write_one_character_statistics(workbook, error_records)
    workbook.save(output_path)
