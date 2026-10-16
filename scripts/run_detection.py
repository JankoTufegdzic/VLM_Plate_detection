#!/usr/bin/env python3
"""
run_detection.py
================
Batch detection script.

For every image in `dataset/images/` and every model in `config.yaml`, sends
the image to Ollama, collects the raw prediction, and writes a combined JSON
results file to `results/raw_results.json`.

Usage::

    python scripts/run_detection.py
"""

from __future__ import annotations

# Support direct execution from the repository root: python scripts/<name>.py
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import sys
import random
from pathlib import Path

import yaml

from src.detector import PlateDetector, SUPPORTED_METHODS
from src.evaluator import (
    evaluate,
    output_is_good,
    readable_plate_match_details,
    readable_plate_success_rate,
    readable_text_exact_match,
)
from src.excel_report import save_excel_report
from src.utils import (
    count_plates,
    dataset_images_and_ground_truth,
    format_approach_name,
    parse_plate_sequence,
    save_results,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one-stage and/or count-conditioned VLM inference."
    )
    parser.add_argument(
        "--config",
        default='configs/config.yaml',
        help="YAML configuration file (default: config.yaml).",
    )
    return parser.parse_args()


def load_config(config_path: str | Path = 'configs/config.yaml') -> dict:
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def format_expected(reference: str) -> str:
    """Describe known ground truth without presenting unknown text as a label."""
    readable_plates, total_count = parse_plate_sequence(reference)
    if total_count == 0:
        return "0 plates"

    unreadable_count = total_count - len(readable_plates)
    plate_word = "plate" if total_count == 1 else "plates"
    details = [f"{total_count} {plate_word}"]
    if readable_plates:
        details.append(f"readable: {', '.join(readable_plates)}")
    if unreadable_count:
        registration_word = (
            "registration" if unreadable_count == 1 else "registrations"
        )
        details.append(f"unknown {registration_word}: {unreadable_count}")
    return "; ".join(details)


def format_percent(value: float | None) -> str:
    """Format an optional ratio as a percentage."""
    return f"{value:.2%}" if value is not None else "N/A"


def format_number(value: float | None, decimals: int = 3) -> str:
    """Format an optional numeric metric."""
    return f"{value:.{decimals}f}" if value is not None else "N/A"


def print_model_summary(model: str, stats: dict) -> None:
    """Print cumulative metrics after one model completes its image batch."""
    print()
    print("-" * 72)
    print(f"CUMULATIVE RESULTS: {model}")
    print("-" * 72)
    print(
        f"  Images:                    {stats['n_images']} "
        f"({stats['n_text_images']} with readable ground-truth text)"
    )
    print(
        f"  Errors:                    {stats['n_errors']} "
        f"({format_percent(stats['error_rate'])})"
    )
    print(
        f"  Good / not good outputs:   "
        f"{stats['good_output_count']}/"
        f"{stats['not_good_output_count']} "
        f"({format_percent(stats['good_output_rate'])} good)"
    )
    print(f"  Text exact accuracy:       {format_percent(stats['exact_match'])}")
    print(f"  Mean character error rate: {format_number(stats['mean_cer'], 4)}")
    print(
        "  Readable-plate recall:     "
        f"{format_percent(stats['readable_plate_recall'])} "
        f"({stats['matched_readable_plate_count']}/"
        f"{stats['readable_plate_count']})"
    )
    print(
        f"  Plate-count accuracy:      "
        f"{format_percent(stats['plate_count_accuracy'])}"
    )
    print(
        f"  Mean plate-count error:    "
        f"{format_number(stats['mean_plate_count_error'], 4)}"
    )
    print(
        f"  Mean plate-count bias:     "
        f"{format_number(stats['mean_plate_count_bias'], 4)}"
    )
    print(
        f"  Expected/detected plates:  "
        f"{stats['ground_truth_plate_count']}/"
        f"{stats['detected_plate_count']} "
        f"(difference {stats['plate_count_difference']:+d})"
    )
    print(
        f"  Inference time (seconds):  total "
        f"{stats['total_elapsed_seconds']:.3f}, "
        f"mean {format_number(stats['mean_elapsed_seconds'])}, "
        f"median {format_number(stats['median_elapsed_seconds'])}, "
        f"P95 {format_number(stats['p95_elapsed_seconds'])}"
    )
    print(
        f"  Throughput:                "
        f"{format_number(stats['throughput_images_per_minute'])} images/min"
    )
    if stats.get("stage1_count_accuracy") is not None:
        print(
            "  Stage 1 output success:     "
            f"{format_percent(stats['stage1_output_success_rate'])}"
        )
        print(
            "  Stage 1 count accuracy:    "
            f"{format_percent(stats['stage1_count_accuracy'])}"
        )
        print(
            "  Stage 1 count MAE/bias:    "
            f"{format_number(stats['stage1_mean_count_error'], 4)} / "
            f"{format_number(stats['stage1_mean_count_bias'], 4)}"
        )
        print(
            "  Stage 1 / Stage 2 time:    "
            f"{format_number(stats['mean_stage1_elapsed_seconds'])} / "
            f"{format_number(stats['mean_stage2_elapsed_seconds'])} s"
        )
        print(
            "  Count consistency:         "
            f"{format_percent(stats['count_consistency_rate'])}"
        )
    print("-" * 72)


def print_final_comparison(summary: dict[str, dict]) -> None:
    """Print a final side-by-side comparison of every completed model."""
    headers = [
        "Model",
        "Good",
        "Not Good",
        "Good Rate",
        "Text Exact",
        "Read Recall",
        "Mean CER",
        "Count Acc",
        "Count MAE",
        "Count Bias",
        "GT Plates",
        "Detected",
        "Avg Time",
        "P95 Time",
        "Errors",
    ]
    widths = [46, 6, 8, 10, 11, 11, 10, 10, 10, 10, 9, 8, 10, 9, 7]
    header_line = "  ".join(
        header.ljust(width) for header, width in zip(headers, widths)
    )
    separator = "-" * len(header_line)

    print()
    print("=" * len(header_line))
    print("FINAL MODEL COMPARISON")
    print("=" * len(header_line))
    print(header_line)
    print(separator)

    sorted_models = sorted(
        summary.items(),
        key=lambda item: (
            item[1]["exact_match"] is not None,
            item[1]["exact_match"] or 0.0,
            item[1]["plate_count_accuracy"],
        ),
        reverse=True,
    )
    for model, stats in sorted_models:
        row = [
            model,
            str(stats["good_output_count"]),
            str(stats["not_good_output_count"]),
            format_percent(stats["good_output_rate"]),
            format_percent(stats["exact_match"]),
            format_percent(stats["readable_plate_recall"]),
            format_number(stats["mean_cer"], 4),
            format_percent(stats["plate_count_accuracy"]),
            format_number(stats["mean_plate_count_error"], 4),
            format_number(stats["mean_plate_count_bias"], 4),
            str(stats["ground_truth_plate_count"]),
            str(stats["detected_plate_count"]),
            format_number(stats["mean_elapsed_seconds"], 2),
            format_number(stats["p95_elapsed_seconds"], 2),
            str(stats["n_errors"]),
        ]
        print(
            "  ".join(
                value.ljust(width) for value, width in zip(row, widths)
            )
        )

    print(separator)
    print()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    models: list[str] = cfg["models"]
    methods: list[str] = cfg.get("inference", {}).get(
        "methods",
        ["one_stage"],
    )
    invalid_methods = sorted(set(methods) - SUPPORTED_METHODS)
    if invalid_methods:
        supported = ", ".join(sorted(SUPPORTED_METHODS))
        invalid = ", ".join(invalid_methods)
        print(
            f"[ERROR] Unsupported inference method(s): {invalid}. "
            f"Supported methods: {supported}."
        )
        sys.exit(2)
    if not methods:
        print("[ERROR] Configure at least one inference method.")
        sys.exit(2)

    images_dir = Path(cfg["data"]["images_dir"])
    max_images: int | None = cfg["data"].get("max_images")
    random_seed: int = cfg["data"].get("random_seed", 42)
    filename_delimiter: str = cfg["data"]["filename_delimiter"]
    output_path = Path(f"{cfg['output']['results_dir']}/raw_results.json")
    summary_output_path = Path(
        f"{cfg['output']['results_dir']}/evaluation_summary.json"
    )
    excel_output_path = Path(
        f"{cfg['output']['results_dir']}/plate_recognition_report.xlsx"
    )
    prompt: str = cfg["prompt"]
    two_stage_config: dict = cfg.get("two_stage", {})
    count_prompt: str | None = two_stage_config.get("count_prompt")
    count_conditioned_prompt: str | None = two_stage_config.get(
        "recognition_prompt"
    )
    if "two_stage_count_conditioned" in methods and (
        not count_prompt or not count_conditioned_prompt
    ):
        print(
            "[ERROR] two_stage.count_prompt and "
            "two_stage.recognition_prompt are required for two-stage "
            "inference."
        )
        sys.exit(2)
    ollama_host: str = cfg["ollama"]["host"]
    ollama_timeout: int = cfg["ollama"]["timeout"]
    ollama_context_size: int = cfg["ollama"]["context_size"]
    max_image_dimension: int = cfg["ollama"]["max_image_dimension"]

    try:
        all_images, configured_ground_truth = (
            dataset_images_and_ground_truth(
                images_dir,
                delimiter=filename_delimiter,
                ground_truth_manifest=cfg["data"].get(
                    "ground_truth_manifest"
                ),
            )
        )
    except (OSError, ValueError) as exc:
        print(f"[ERROR] Invalid dataset configuration: {exc}")
        sys.exit(2)
    if (
        max_images is not None
        and max_images > 0
        and max_images < len(all_images)
    ):
        images = random.Random(random_seed).sample(all_images, max_images)
        selection_description = (
            f"random sample (seed {random_seed})"
        )
    else:
        images = all_images
        selection_description = "all images"
    if not images:
        print(f"[ERROR] No images found in '{images_dir}'. Please add plate images first.")
        sys.exit(1)

    print(
        f"Running {len(images)} of {len(all_images)} image(s) "
        f"with {len(models)} model(s) and {len(methods)} method(s): "
        f"{selection_description}."
    )
    print(f"Models: {models}")
    print(f"Methods: {methods}")
    print(f"Results: {output_path}")
    print(f"Summaries: {summary_output_path}")
    print(f"Excel report: {excel_output_path}")

    all_results: list[dict] = []
    cumulative_summary: dict[str, dict] = {}
    ground_truth = {
        image.name: configured_ground_truth[image.name] for image in images
    }
    total_runs = len(images) * len(models) * len(methods)
    completed_runs = 0

    for model in models:
        print()
        print("=" * 72)
        print(f"MODEL: {model}")
        print("=" * 72)
        detector = PlateDetector(
            model=model,
            prompt=prompt,
            count_prompt=count_prompt,
            count_conditioned_prompt=count_conditioned_prompt,
            host=ollama_host,
            timeout=ollama_timeout,
            context_size=ollama_context_size,
            max_image_dimension=max_image_dimension,
        )
        model_failure: str | None = None
        for method in methods:
            approach = format_approach_name(model, method)
            print()
            print("-" * 72)
            print(f"METHOD: {method}")
            print("-" * 72)
            method_results: list[dict] = []

            for image_index, image_path in enumerate(images, start=1):
                completed_runs += 1
                reference = ground_truth[image_path.name]
                reference_count = count_plates(reference)

                print()
                print(
                    f"[{completed_runs}/{total_runs}] "
                    f"Image {image_index}/{len(images)}: {image_path.name}"
                )
                print(f"  Expected:    {format_expected(reference)}")

                if model_failure is None:
                    result = detector.detect(image_path, method=method)
                else:
                    result = {
                        "filename": image_path.name,
                        "model": model,
                        "method": method,
                        "raw_output": None,
                        "plates": None,
                        "predicted": None,
                        "elapsed_seconds": None,
                        "error": (
                            "Skipped because model is unavailable: "
                            f"{model_failure}"
                        ),
                        "fatal_error": True,
                        "stage1_raw_output": None,
                        "stage1_plate_count": None,
                        "stage1_elapsed_seconds": None,
                        "stage2_elapsed_seconds": None,
                        "count_consistent": None,
                    }
                all_results.append(result)
                method_results.append(result)
                save_results(all_results, output_path)

                if result.get("stage1_raw_output") is not None:
                    stage1_count_display = result.get("stage1_plate_count")
                    if stage1_count_display is None:
                        stage1_count_display = "ERROR"
                    print(
                        "  Stage 1 count: "
                        f"{stage1_count_display}"
                    )
                    print(
                        "  Stage 1 raw:   "
                        f"{result['stage1_raw_output']}"
                    )

                if result["error"]:
                    print("  Model output: ERROR")
                    if readable_text_exact_match(reference, "") is None:
                        print("  Text match:  N/A (registration unknown)")
                    else:
                        print("  Text match:  NO")
                    print("  Count:       0 detected")
                    if result["elapsed_seconds"] is not None:
                        print(
                            f"  Time:        "
                            f"{result['elapsed_seconds']:.3f} s"
                        )
                    print(f"  Error:       {result['error']}")
                    if result.get("fatal_error") and model_failure is None:
                        model_failure = result["error"]
                        print(
                            "  Model state: UNAVAILABLE; remaining images "
                            "for this model will be skipped."
                        )
                    continue

                predicted = result["predicted"] or ""
                detected_count = count_plates(predicted)
                text_match = readable_text_exact_match(reference, predicted)
                count_match = detected_count == reference_count
                matched_plates, missing_plates = readable_plate_match_details(
                    reference,
                    predicted,
                )
                success_rate = readable_plate_success_rate(
                    reference,
                    predicted,
                )
                good_output = output_is_good(reference, predicted)

                raw_output = result["raw_output"] or ""
                if "\n" in raw_output:
                    print("  Model output:")
                    for output_line in raw_output.splitlines():
                        print(f"    {output_line}")
                else:
                    print(f"  Model output: {raw_output or '<empty>'}")

                detected_plates = result["plates"]
                print("  Detected plates:")
                if detected_plates:
                    for plate_index, plate in enumerate(
                        detected_plates,
                        start=1,
                    ):
                        registration = (
                            plate if plate is not None else "<unreadable>"
                        )
                        print(f"    {plate_index}. {registration}")
                else:
                    print("    (none)")

                if text_match is None:
                    print("  Text match:  N/A (registration unknown)")
                else:
                    print(
                        f"  Text match:  "
                        f"{'YES' if text_match else 'NO'}"
                    )
                    print(
                        f"  Correct:     "
                        f"{', '.join(matched_plates) if matched_plates else '(none)'}"
                    )
                    if missing_plates:
                        print(f"  Missing:     {', '.join(missing_plates)}")
                    print(
                        f"  Success:     {len(matched_plates)}/"
                        f"{len(matched_plates) + len(missing_plates)} "
                        f"({format_percent(success_rate)})"
                    )
                print(
                    f"  Plate count: {detected_count}/{reference_count} "
                    f"({'MATCH' if count_match else 'DIFFERENT'})"
                )
                if result.get("count_consistent") is not None:
                    print(
                        "  Count link:  "
                        f"{'CONSISTENT' if result['count_consistent'] else 'DIFFERENT'}"
                    )
                    print(
                        "  Stage times: "
                        f"{result['stage1_elapsed_seconds']:.3f} + "
                        f"{result['stage2_elapsed_seconds']:.3f} s"
                    )
                print(
                    f"  Quality:     "
                    f"{'GOOD' if good_output else 'NOT GOOD'}"
                )
                print(f"  Time:        {result['elapsed_seconds']:.3f} s")

            method_summary = evaluate(method_results, ground_truth)[approach]
            cumulative_summary[approach] = method_summary
            save_results(cumulative_summary, summary_output_path)
            print_model_summary(approach, method_summary)

    print_final_comparison(cumulative_summary)
    save_excel_report(
        all_results,
        cumulative_summary,
        ground_truth,
        excel_output_path,
    )

    print()
    print("=" * 72)
    print(f"COMPLETE: {len(all_results)} result(s) saved to '{output_path}'.")
    print(f"Model summaries saved to '{summary_output_path}'.")
    print(f"Excel report saved to '{excel_output_path}'.")
    print("=" * 72)


if __name__ == "__main__":
    main()
