"""Merge completed VLM and YOLO11x+OCR runs into one comparable report."""

from __future__ import annotations

# Support direct execution from the repository root: python scripts/<name>.py
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.evaluator import evaluate
from src.excel_report import SUMMARY_COLUMNS, save_excel_report
from src.utils import (
    dataset_images_and_ground_truth,
    format_approach_name,
)
from src.yolo_report import render_table_image


DEFAULT_VLM_RESULTS = Path('results/vlm/baseline/raw_results.json')
DEFAULT_OCR_RESULTS_DIR = Path(
    'results/yolo/morsetechlab_yolo11x/ocr_results'
)
DEFAULT_DATASET_DIR = Path('data/serbian/images')
OUTPUT_STEM = "all_vlm_vs_yolo_ocr"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge existing VLM and YOLO11x+OCR raw inference results and "
            "evaluate every model with the same metrics. No inference or "
            "training is performed."
        )
    )
    parser.add_argument(
        "--vlm-results",
        type=Path,
        default=DEFAULT_VLM_RESULTS,
        help=f"VLM raw-results JSON (default: {DEFAULT_VLM_RESULTS}).",
    )
    parser.add_argument(
        "--ocr-results-dir",
        type=Path,
        default=DEFAULT_OCR_RESULTS_DIR,
        help=(
            "Directory containing one OCR backend directory per model "
            f"(default: {DEFAULT_OCR_RESULTS_DIR})."
        ),
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help=f"Evaluation image directory (default: {DEFAULT_DATASET_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory (default: the OCR results directory).",
    )
    parser.add_argument(
        "--filename-delimiter",
        default="_",
        help="Delimiter between plates in filenames (default: _).",
    )
    parser.add_argument(
        "--ground-truth-manifest",
        type=Path,
        help=(
            "Optional external-dataset manifest. When supplied, native "
            "annotations replace filename-derived ground truth."
        ),
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def validate_rows(rows: Any, source: Path) -> list[dict[str, Any]]:
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{source} must contain a non-empty JSON list.")
    required = {"filename", "model", "predicted"}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{source}: row {index} is not an object.")
        missing = required - row.keys()
        if missing:
            raise ValueError(
                f"{source}: row {index} is missing {sorted(missing)}."
            )
    return rows


def collect_results(
    vlm_results_path: Path,
    ocr_results_dir: Path,
) -> tuple[list[dict[str, Any]], list[Path]]:
    """Load source rows and add unambiguous pipeline labels."""
    source_paths = [vlm_results_path]
    ocr_paths = sorted(ocr_results_dir.glob("*/raw_results.json"))
    if not ocr_paths:
        raise FileNotFoundError(
            f"No OCR raw-results files found below {ocr_results_dir}."
        )
    source_paths.extend(ocr_paths)

    merged: list[dict[str, Any]] = []
    vlm_rows = validate_rows(load_json(vlm_results_path), vlm_results_path)
    for row in vlm_rows:
        copied = dict(row)
        copied["pipeline"] = "VLM"
        copied["original_model"] = row["model"]
        copied["model"] = f"VLM | {row['model']}"
        copied["source_result_path"] = str(vlm_results_path)
        merged.append(copied)

    for path in ocr_paths:
        rows = validate_rows(load_json(path), path)
        for row in rows:
            copied = dict(row)
            copied["pipeline"] = "YOLO11x + OCR"
            copied["original_model"] = row["model"]
            copied["source_result_path"] = str(path)
            merged.append(copied)

    return merged, source_paths


def validate_comparability(
    results: list[dict[str, Any]],
    dataset_filenames: set[str],
) -> dict[str, int]:
    """Require exactly one row per dataset image for every model."""
    model_filenames: dict[str, list[str]] = defaultdict(list)
    for row in results:
        model_filenames[row["model"]].append(row["filename"])

    errors: list[str] = []
    counts: dict[str, int] = {}
    for model, filenames in sorted(model_filenames.items()):
        counts[model] = len(filenames)
        duplicates = sorted(
            filename
            for filename, count in Counter(filenames).items()
            if count > 1
        )
        observed = set(filenames)
        missing = sorted(dataset_filenames - observed)
        extra = sorted(observed - dataset_filenames)
        if duplicates or missing or extra:
            errors.append(
                f"{model}: duplicates={len(duplicates)}, "
                f"missing={len(missing)}, extra={len(extra)}"
            )

    if errors:
        raise ValueError(
            "The source runs are not directly comparable with the dataset:\n"
            + "\n".join(errors)
        )
    return counts


def pipeline_for_model(
    model: str,
    results: list[dict[str, Any]],
) -> str:
    pipelines = {
        row["pipeline"]
        for row in results
        if format_approach_name(
            row["model"],
            row.get("method"),
        )
        == model
    }
    if len(pipelines) != 1:
        raise ValueError(f"Model {model!r} has ambiguous pipeline labels.")
    return pipelines.pop()


def write_summary_csv(
    summary_rows: list[dict[str, Any]],
    path: Path,
) -> None:
    columns = ["pipeline", *(key for _heading, key in SUMMARY_COLUMNS)]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(summary_rows)


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir or args.ocr_results_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_paths, ground_truth = dataset_images_and_ground_truth(
        args.dataset_dir,
        delimiter=args.filename_delimiter,
        ground_truth_manifest=args.ground_truth_manifest,
    )
    if not dataset_paths:
        raise FileNotFoundError(
            f"No JPEG or PNG images found in {args.dataset_dir}."
        )
    dataset_filenames = {path.name for path in dataset_paths}
    results, source_paths = collect_results(
        args.vlm_results,
        args.ocr_results_dir,
    )
    rows_per_model = validate_comparability(results, dataset_filenames)
    summary = evaluate(results, ground_truth)

    summary_rows = [
        {
            "pipeline": pipeline_for_model(model, results),
            "model": model,
            **stats,
        }
        for model, stats in summary.items()
    ]
    summary_rows.sort(
        key=lambda row: (
            row["exact_match"] is not None,
            row["exact_match"] or 0.0,
            row["readable_plate_recall"] or 0.0,
        ),
        reverse=True,
    )

    workbook_path = output_dir / f"{OUTPUT_STEM}_results.xlsx"
    save_excel_report(results, summary, ground_truth, workbook_path)
    save_json(results, output_dir / f"{OUTPUT_STEM}_raw_results.json")
    save_json(summary_rows, output_dir / f"{OUTPUT_STEM}_summary.json")
    write_summary_csv(
        summary_rows,
        output_dir / f"{OUTPUT_STEM}_summary.csv",
    )

    visible_columns = [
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
        [label for _key, label in visible_columns],
        [
            [row.get(key) for key, _label in visible_columns]
            for row in summary_rows
        ],
        output_dir / f"{OUTPUT_STEM}_summary.png",
        title="All VLMs vs YOLO11x + OCR - common evaluation metrics",
        character_widths=[14, 42, 12, 11, 10, 12, 13, 13],
    )

    manifest = {
        "dataset_dir": str(args.dataset_dir),
        "filename_delimiter": args.filename_delimiter,
        "ground_truth_manifest": (
            str(args.ground_truth_manifest)
            if args.ground_truth_manifest
            else None
        ),
        "source_result_files": [str(path) for path in source_paths],
        "model_count": len(summary),
        "dataset_image_count": len(dataset_filenames),
        "merged_result_row_count": len(results),
        "rows_per_model": rows_per_model,
        "workbook": str(workbook_path),
        "comparison_contract": (
            "Every model is re-evaluated from raw per-image predictions "
            "against the same dataset_for_yolo filename ground truth."
        ),
        "timing_note": (
            "VLM time is VLM inference time. YOLO11x+OCR time is saved "
            "YOLO detector inference time plus measured OCR recognition time."
        ),
    }
    save_json(manifest, output_dir / f"{OUTPUT_STEM}_manifest.json")

    print(
        f"Created {workbook_path.resolve()}\n"
        f"Models: {len(summary)}; images/model: {len(dataset_filenames)}; "
        f"merged rows: {len(results)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
