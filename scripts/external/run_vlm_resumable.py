#!/usr/bin/env python3
"""Run the configured VLM matrix with per-image checkpoint/resume support."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.detector import PlateDetector, SUPPORTED_METHODS  # noqa: E402
from src.evaluator import evaluate  # noqa: E402
from src.excel_report import save_excel_report  # noqa: E402
from src.utils import (  # noqa: E402
    dataset_images_and_ground_truth,
    format_approach_name,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run VLM inference and resume from raw_results.json."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Discard saved VLM rows and run the complete matrix again.",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Rerun only saved rows whose previous inference had an error.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML object in {path}.")
    return value


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError(f"Expected a JSON result list in {path}.")
    return value


def save_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    # On Windows, antivirus/indexing software can briefly hold the destination
    # file open between writes. Retry the atomic replacement so a transient
    # file lock does not terminate a multi-hour inference run.
    for attempt in range(10):
        try:
            temporary_path.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(min(0.1 * (2**attempt), 2.0))


def result_key(row: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    return row.get("model"), row.get("method"), row.get("filename")


def ordered_rows(
    results_by_key: dict[tuple[str, str, str], dict[str, Any]],
    models: list[str],
    methods: list[str],
    filenames: list[str],
) -> list[dict[str, Any]]:
    return [
        results_by_key[(model, method, filename)]
        for model in models
        for method in methods
        for filename in filenames
        if (model, method, filename) in results_by_key
    ]


def skipped_result(
    *,
    model: str,
    method: str,
    filename: str,
    model_failure: str,
) -> dict[str, Any]:
    return {
        "filename": filename,
        "model": model,
        "method": method,
        "raw_output": None,
        "plates": None,
        "predicted": None,
        "elapsed_seconds": None,
        "error": f"Skipped because model is unavailable: {model_failure}",
        "fatal_error": True,
        "stage1_raw_output": None,
        "stage1_plate_count": None,
        "stage1_elapsed_seconds": None,
        "stage2_elapsed_seconds": None,
        "count_consistent": None,
    }


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_yaml(config_path)
    models = list(dict.fromkeys(config.get("models") or []))
    methods = list(
        dict.fromkeys(
            config.get("inference", {}).get("methods") or ["one_stage"]
        )
    )
    if not models:
        raise ValueError("The generated VLM config has no models.")
    invalid_methods = sorted(set(methods) - SUPPORTED_METHODS)
    if invalid_methods:
        raise ValueError(f"Unsupported VLM methods: {', '.join(invalid_methods)}")

    data_config = config["data"]
    images, ground_truth = dataset_images_and_ground_truth(
        data_config["images_dir"],
        delimiter=str(data_config.get("filename_delimiter", "_")),
        ground_truth_manifest=data_config.get("ground_truth_manifest"),
    )
    filenames = [image.name for image in images]
    expected_keys = {
        (model, method, filename)
        for model in models
        for method in methods
        for filename in filenames
    }
    output_dir = Path(config["output"]["results_dir"])
    raw_path = output_dir / "raw_results.json"
    summary_path = output_dir / "evaluation_summary.json"
    report_path = output_dir / "plate_recognition_report.xlsx"

    existing = [] if args.force else load_rows(raw_path)
    results_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in existing:
        key = result_key(row)
        if key not in expected_keys:
            continue
        if args.retry_errors and row.get("error"):
            continue
        results_by_key[key] = row

    completed_before_start = len(results_by_key)
    total = len(expected_keys)
    print(
        f"Resumable VLM sweep: {len(models)} models x {len(methods)} methods "
        f"x {len(images)} images = {total} result rows.\n"
        f"Already complete: {completed_before_start}; remaining: "
        f"{total - completed_before_start}.\nResults: {raw_path}",
        flush=True,
    )

    prompt = str(config["prompt"])
    two_stage = config.get("two_stage", {})
    ollama_config = config["ollama"]
    processed = completed_before_start
    for model in models:
        detector = PlateDetector(
            model=model,
            prompt=prompt,
            count_prompt=two_stage.get("count_prompt"),
            count_conditioned_prompt=two_stage.get("recognition_prompt"),
            host=str(ollama_config["host"]),
            timeout=int(ollama_config["timeout"]),
            context_size=int(ollama_config["context_size"]),
            max_image_dimension=int(ollama_config["max_image_dimension"]),
        )
        model_failure: str | None = None
        for method in methods:
            approach = format_approach_name(model, method)
            print(f"\n{approach}", flush=True)
            for image_index, image_path in enumerate(images, start=1):
                key = (model, method, image_path.name)
                if key in results_by_key:
                    continue
                if model_failure is None:
                    result = detector.detect(image_path, method=method)
                else:
                    result = skipped_result(
                        model=model,
                        method=method,
                        filename=image_path.name,
                        model_failure=model_failure,
                    )
                results_by_key[key] = result
                processed += 1
                save_json(
                    ordered_rows(results_by_key, models, methods, filenames),
                    raw_path,
                )
                status = "ERROR" if result.get("error") else "OK"
                print(
                    f"  [{processed}/{total}] {image_index}/{len(images)} "
                    f"{image_path.name}: {status}",
                    flush=True,
                )
                if result.get("fatal_error") and model_failure is None:
                    model_failure = str(result.get("error") or "unknown fatal error")

            current_rows = ordered_rows(results_by_key, models, methods, filenames)
            current_summary = evaluate(current_rows, ground_truth)
            save_json(current_summary, summary_path)

    final_rows = ordered_rows(results_by_key, models, methods, filenames)
    if len(final_rows) != total:
        raise RuntimeError(
            f"VLM sweep ended with {len(final_rows)}/{total} result rows."
        )
    final_summary = evaluate(final_rows, ground_truth)
    save_json(final_summary, summary_path)
    save_excel_report(final_rows, final_summary, ground_truth, report_path)
    print(
        f"\nComplete: {len(final_rows)} rows.\n"
        f"Summary: {summary_path}\nReport: {report_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted; the last completed image is checkpointed.", file=sys.stderr)
        raise SystemExit(130)
