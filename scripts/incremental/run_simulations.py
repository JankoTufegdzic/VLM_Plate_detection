#!/usr/bin/env python3
"""Repeated nested-subset simulations from completed model predictions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Font, PatternFill  # noqa: E402

from src.evaluator import evaluate  # noqa: E402
from src.external_evaluator import evaluate_external_results  # noqa: E402
from src.utils import (  # noqa: E402
    dataset_images_and_ground_truth,
    format_approach_name,
)


DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / 'results/incremental/subsets'
DEFAULT_REPEATS = 100
DEFAULT_SEED = 20260804
CLASSICAL_PIPELINE = "YOLO11x + FastPlateOCR"
CLASSICAL_MODEL = (
    "MorseTechLab YOLO11x License Plate + "
    "FastPlateOCR cct-s-v2-global-model"
)
METHODS = ("one_stage", "two_stage_count_conditioned")
METRICS = (
    "good_output_rate",
    "exact_match",
    "mean_cer",
    "readable_plate_recall",
    "plate_count_accuracy",
    "mean_plate_count_error",
    "known_character_recall",
    "masked_pattern_compatible_rate",
    "localization_precision_iou50",
    "localization_recall_iou50",
    "localization_f1_iou50",
    "localization_ap50",
    "mean_elapsed_seconds",
    "error_rate",
)
HIGHER_IS_BETTER_METRICS = (
    "good_output_rate",
    "exact_match",
    "readable_plate_recall",
    "plate_count_accuracy",
    "known_character_recall",
    "masked_pattern_compatible_rate",
    "localization_precision_iou50",
    "localization_recall_iou50",
    "localization_f1_iou50",
    "localization_ap50",
)


@dataclass
class DatasetBundle:
    dataset: str
    display_name: str
    filenames: list[str]
    ground_truth: dict[str, str]
    results: list[dict[str, Any]]
    approach_pipelines: dict[str, str]
    source_paths: list[Path]
    manifest: dict[str, Any] | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate model metrics as nested evaluation subsets grow, "
            "using saved predictions rather than repeating inference."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--methods",
        choices=["all", *METHODS],
        default="all",
        help="VLM inference method(s) to include (default: all).",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_methods(value: str) -> set[str]:
    return set(METHODS if value == "all" else [value])


def prepare_results(
    vlm_path: Path,
    ocr_path: Path,
    methods: set[str],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    vlm_rows = load_json(vlm_path)
    ocr_rows = load_json(ocr_path)
    if not isinstance(vlm_rows, list) or not isinstance(ocr_rows, list):
        raise ValueError("Raw result inputs must be JSON lists.")

    output: list[dict[str, Any]] = []
    pipelines: dict[str, str] = {}
    for row in vlm_rows:
        method = row.get("method")
        if method not in methods:
            continue
        copied = dict(row)
        copied["pipeline"] = "VLM"
        approach = format_approach_name(str(row["model"]), str(method))
        pipelines[approach] = "VLM"
        output.append(copied)
    for row in ocr_rows:
        copied = dict(row)
        copied["pipeline"] = CLASSICAL_PIPELINE
        copied["method"] = None
        copied["source_model"] = row["model"]
        copied["model"] = CLASSICAL_MODEL
        pipelines[CLASSICAL_MODEL] = CLASSICAL_PIPELINE
        output.append(copied)
    return output, pipelines


def validate_coverage(bundle: DatasetBundle) -> None:
    expected = set(bundle.filenames)
    grouped: dict[str, list[str]] = defaultdict(list)
    for row in bundle.results:
        approach = format_approach_name(row["model"], row.get("method"))
        grouped[approach].append(row["filename"])
    if set(grouped) != set(bundle.approach_pipelines):
        raise ValueError(f"{bundle.dataset}: inconsistent approach metadata.")
    for approach, filenames in grouped.items():
        if len(filenames) != len(expected) or set(filenames) != expected:
            raise ValueError(
                f"{bundle.dataset}/{approach}: expected exactly one result "
                f"for each of {len(expected)} images."
            )


def load_bundles(methods: set[str]) -> list[DatasetBundle]:
    serbian_vlm = REPOSITORY_ROOT / 'results/vlm/prompt_ablation' / "raw_results.json"
    serbian_ocr = (
        REPOSITORY_ROOT
        / 'results/yolo'
        / "morsetechlab_yolo11x"
        / "ocr_results"
        / "fastplateocr_cct_s_v2_global"
        / "raw_results.json"
    )
    images, ground_truth = dataset_images_and_ground_truth(
        REPOSITORY_ROOT / "data/serbian/images"
    )
    results, pipelines = prepare_results(serbian_vlm, serbian_ocr, methods)
    bundles = [
        DatasetBundle(
            dataset="serbian",
            display_name="Serbian local dataset",
            filenames=[path.name for path in images],
            ground_truth=ground_truth,
            results=results,
            approach_pipelines=pipelines,
            source_paths=[serbian_vlm, serbian_ocr],
        )
    ]

    for dataset, display_name in (
        ("openalpr_eu", "OpenALPR-EU"),
        ("uc3m_lp", "UC3M-LP test split"),
    ):
        root = REPOSITORY_ROOT / 'results/external/model_sweep' / dataset
        manifest_path = root / "manifest.json"
        vlm_path = root / "vlm" / "raw_results.json"
        ocr_path = (
            root
            / "yolo_ocr"
            / "fastplateocr_cct_s_v2_global"
            / "raw_results.json"
        )
        manifest = load_json(manifest_path)
        records = manifest.get("records") or []
        filenames = [record["filename"] for record in records]
        ground_truth = {
            record["filename"]: record["ground_truth"] for record in records
        }
        results, pipelines = prepare_results(vlm_path, ocr_path, methods)
        bundles.append(
            DatasetBundle(
                dataset=dataset,
                display_name=display_name,
                filenames=filenames,
                ground_truth=ground_truth,
                results=results,
                approach_pipelines=pipelines,
                source_paths=[manifest_path, vlm_path, ocr_path],
                manifest=manifest,
            )
        )

    for bundle in bundles:
        validate_coverage(bundle)
    return bundles


def schedule_for_bundles(
    bundles: list[DatasetBundle],
) -> list[dict[str, Any]]:
    serbian = next(bundle for bundle in bundles if bundle.dataset == "serbian")
    serbian_sizes = list(range(50, len(serbian.filenames), 50))
    if not serbian_sizes or serbian_sizes[-1] != len(serbian.filenames):
        serbian_sizes.append(len(serbian.filenames))

    rows: list[dict[str, Any]] = []
    previous_sizes = {bundle.dataset: 0 for bundle in bundles}
    for level, serbian_size in enumerate(serbian_sizes, start=1):
        fraction = serbian_size / len(serbian.filenames)
        for bundle in bundles:
            sample_size = math.floor(fraction * len(bundle.filenames) + 0.5)
            sample_size = max(previous_sizes[bundle.dataset] + 1, sample_size)
            sample_size = min(len(bundle.filenames), sample_size)
            previous_sizes[bundle.dataset] = sample_size
            rows.append(
                {
                    "level": level,
                    "dataset": bundle.dataset,
                    "dataset_images": len(bundle.filenames),
                    "serbian_reference_size": serbian_size,
                    "target_fraction": fraction,
                    "target_percent": fraction * 100,
                    "sample_size": sample_size,
                    "actual_fraction": sample_size / len(bundle.filenames),
                    "actual_percent": sample_size / len(bundle.filenames) * 100,
                }
            )
    return rows


def subset_summary(
    bundle: DatasetBundle,
    selected_filenames: set[str],
) -> list[dict[str, Any]]:
    selected_results = [
        row for row in bundle.results if row["filename"] in selected_filenames
    ]
    selected_ground_truth = {
        filename: bundle.ground_truth[filename]
        for filename in selected_filenames
    }
    if bundle.manifest is None:
        summary = evaluate(selected_results, selected_ground_truth)
        return [
            {
                "model": approach,
                "pipeline": bundle.approach_pipelines[approach],
                **metrics,
            }
            for approach, metrics in summary.items()
        ]

    subset_manifest = {
        **bundle.manifest,
        "records": [
            record
            for record in bundle.manifest["records"]
            if record["filename"] in selected_filenames
        ],
    }
    summaries, _per_image = evaluate_external_results(
        selected_results,
        subset_manifest,
    )
    return summaries


def simulate(
    bundles: list[DatasetBundle],
    schedule: list[dict[str, Any]],
    *,
    repeats: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    schedule_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in schedule:
        schedule_by_dataset[row["dataset"]].append(row)

    metric_rows: list[dict[str, Any]] = []
    order_rows: list[dict[str, Any]] = []
    for repeat in range(1, repeats + 1):
        for dataset_index, bundle in enumerate(bundles):
            repeat_seed = seed + repeat * 10_000 + dataset_index
            order = list(bundle.filenames)
            random.Random(repeat_seed).shuffle(order)
            order_rows.extend(
                {
                    "repeat": repeat,
                    "repeat_seed": repeat_seed,
                    "dataset": bundle.dataset,
                    "filename": filename,
                    "inclusion_rank": rank,
                }
                for rank, filename in enumerate(order, start=1)
            )
            for schedule_row in schedule_by_dataset[bundle.dataset]:
                selected = set(order[: schedule_row["sample_size"]])
                for summary in subset_summary(bundle, selected):
                    row = {
                        "repeat": repeat,
                        "repeat_seed": repeat_seed,
                        "level": schedule_row["level"],
                        "dataset": bundle.dataset,
                        "dataset_images": len(bundle.filenames),
                        "sample_size": schedule_row["sample_size"],
                        "target_fraction": schedule_row["target_fraction"],
                        "actual_fraction": schedule_row["actual_fraction"],
                        "pipeline": summary["pipeline"],
                        "approach": summary["model"],
                    }
                    row.update({metric: summary.get(metric) for metric in METRICS})
                    metric_rows.append(row)
        if repeat == 1 or repeat % 10 == 0 or repeat == repeats:
            print(f"Completed repeat {repeat}/{repeats}", flush=True)
    return metric_rows, order_rows


def mean_sd_ci(values: list[float]) -> tuple[float, float, float, float]:
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) >= 2 else 0.0
    margin = 1.96 * sd / math.sqrt(len(values)) if values else 0.0
    return mean, sd, mean - margin, mean + margin


def aggregate_metrics(metric_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    keys = (
        "level",
        "dataset",
        "dataset_images",
        "sample_size",
        "target_fraction",
        "actual_fraction",
        "pipeline",
        "approach",
    )
    for row in metric_rows:
        groups[tuple(row[key] for key in keys)].append(row)

    output = []
    for group_key, rows in groups.items():
        aggregate = dict(zip(keys, group_key))
        aggregate["repeats"] = len(rows)
        for metric in METRICS:
            values = [float(row[metric]) for row in rows if row[metric] is not None]
            aggregate[f"{metric}_n"] = len(values)
            if values:
                mean, sd, low, high = mean_sd_ci(values)
                aggregate[f"{metric}_mean"] = mean
                aggregate[f"{metric}_sd"] = sd
                aggregate[f"{metric}_ci95_low"] = low
                aggregate[f"{metric}_ci95_high"] = high
            else:
                aggregate[f"{metric}_mean"] = None
                aggregate[f"{metric}_sd"] = None
                aggregate[f"{metric}_ci95_low"] = None
                aggregate[f"{metric}_ci95_high"] = None
        output.append(aggregate)
    output.sort(key=lambda row: (row["dataset"], row["level"], row["approach"]))
    return output


def paired_differences(metric_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index = {
        (row["dataset"], row["level"], row["repeat"], row["approach"]): row
        for row in metric_rows
    }
    vlm_approaches = sorted(
        {row["approach"] for row in metric_rows if row["pipeline"] == "VLM"}
    )
    dataset_levels = sorted(
        {(row["dataset"], row["level"], row["sample_size"], row["actual_fraction"])
         for row in metric_rows}
    )
    repeats = sorted({row["repeat"] for row in metric_rows})
    output: list[dict[str, Any]] = []
    for dataset, level, sample_size, fraction in dataset_levels:
        for approach in vlm_approaches:
            for metric in HIGHER_IS_BETTER_METRICS:
                differences: list[float] = []
                for repeat in repeats:
                    vlm = index.get((dataset, level, repeat, approach))
                    classical = index.get(
                        (dataset, level, repeat, CLASSICAL_MODEL)
                    )
                    if not vlm or not classical:
                        continue
                    left, right = vlm.get(metric), classical.get(metric)
                    if left is not None and right is not None:
                        differences.append(float(left) - float(right))
                if not differences:
                    continue
                mean, sd, low, high = mean_sd_ci(differences)
                tolerance = 1e-12
                output.append(
                    {
                        "dataset": dataset,
                        "level": level,
                        "sample_size": sample_size,
                        "actual_fraction": fraction,
                        "vlm_approach": approach,
                        "classical_approach": CLASSICAL_MODEL,
                        "metric": metric,
                        "paired_repeats": len(differences),
                        "mean_vlm_minus_classical": mean,
                        "sd_difference": sd,
                        "ci95_low": low,
                        "ci95_high": high,
                        "vlm_win_rate": sum(value > tolerance for value in differences)
                        / len(differences),
                        "tie_rate": sum(abs(value) <= tolerance for value in differences)
                        / len(differences),
                        "vlm_loss_rate": sum(value < -tolerance for value in differences)
                        / len(differences),
                    }
                )
    output.sort(
        key=lambda row: (
            row["dataset"], row["metric"], row["level"], row["vlm_approach"]
        )
    )
    return output


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def add_sheet(workbook: Workbook, title: str, rows: list[dict[str, Any]]) -> None:
    sheet = workbook.create_sheet(title)
    if not rows:
        return
    fields = list(rows[0])
    sheet.append(fields)
    for row in rows:
        sheet.append([row.get(field) for field in fields])
    fill = PatternFill("solid", fgColor="1F4E78")
    for cell in sheet[1]:
        cell.font = Font(color="FFFFFF", bold=True)
        cell.fill = fill
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions


def write_workbook(
    schedule: list[dict[str, Any]],
    aggregate: list[dict[str, Any]],
    paired: list[dict[str, Any]],
    metric_rows: list[dict[str, Any]],
    path: Path,
) -> None:
    workbook = Workbook()
    workbook.remove(workbook.active)
    add_sheet(workbook, "Schedule", schedule)
    add_sheet(workbook, "Aggregate Metrics", aggregate)
    add_sheet(workbook, "Paired Differences", paired)
    add_sheet(workbook, "Per Repeat Metrics", metric_rows)
    workbook.save(path)


def plot_curves(aggregate: list[dict[str, Any]], output_dir: Path) -> None:
    matplotlib_dir = output_dir / ".matplotlib"
    matplotlib_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_dir.resolve()))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_metrics = {
        "serbian": ("good_output_rate", "exact_match", "plate_count_accuracy"),
        "openalpr_eu": ("good_output_rate", "exact_match", "plate_count_accuracy"),
        "uc3m_lp": (
            "known_character_recall",
            "plate_count_accuracy",
            "localization_ap50",
        ),
    }
    for dataset, metrics in plot_metrics.items():
        dataset_rows = [row for row in aggregate if row["dataset"] == dataset]
        approaches = sorted({row["approach"] for row in dataset_rows})
        base_models = sorted(
            {
                approach.split(" [", 1)[0]
                for approach in approaches
                if approach != CLASSICAL_MODEL
            }
        )
        color_map = plt.get_cmap("tab10")
        model_colors = {
            model: color_map(index % 10)
            for index, model in enumerate(base_models)
        }
        for metric in metrics:
            fig, axis = plt.subplots(figsize=(16, 8))
            for approach in approaches:
                rows = sorted(
                    (row for row in dataset_rows if row["approach"] == approach),
                    key=lambda row: row["level"],
                )
                means = [row[f"{metric}_mean"] for row in rows]
                if not rows or all(value is None for value in means):
                    continue
                x = [row["actual_fraction"] * 100 for row in rows]
                y = [float(value) for value in means]
                low = [float(row[f"{metric}_ci95_low"]) for row in rows]
                high = [float(row[f"{metric}_ci95_high"]) for row in rows]
                classical = approach == CLASSICAL_MODEL
                base_model = approach.split(" [", 1)[0]
                axis.plot(
                    x,
                    y,
                    label=approach,
                    linewidth=3.0 if classical else 1.5,
                    color="black" if classical else model_colors[base_model],
                    linestyle="-" if classical or "one stage" in approach else "--",
                )
                if classical:
                    axis.fill_between(x, low, high, color="black", alpha=0.12)
            axis.set_xlabel("Evaluation subset (% of dataset)")
            axis.set_ylabel(metric.replace("_", " ").title())
            axis.set_title(f"{dataset}: {metric.replace('_', ' ')} vs labeled sample size")
            axis.grid(alpha=0.25)
            axis.set_xlim(0, 102)
            axis.legend(
                loc="center left",
                bbox_to_anchor=(1.01, 0.5),
                fontsize=8,
            )
            fig.tight_layout()
            fig.savefig(output_dir / f"{dataset}__{metric}.png", dpi=180)
            plt.close(fig)


def main() -> int:
    args = parse_args()
    if args.repeats <= 0:
        raise ValueError("--repeats must be positive.")
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir.is_absolute()
        else (REPOSITORY_ROOT / args.output_dir).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    methods = selected_methods(args.methods)
    bundles = load_bundles(methods)
    schedule = schedule_for_bundles(bundles)
    metric_rows, order_rows = simulate(
        bundles,
        schedule,
        repeats=args.repeats,
        seed=args.seed,
    )
    aggregate = aggregate_metrics(metric_rows)
    paired = paired_differences(metric_rows)

    write_csv(schedule, output_dir / "sample_schedule.csv")
    write_csv(metric_rows, output_dir / "per_repeat_metrics.csv")
    write_csv(aggregate, output_dir / "aggregate_metrics.csv")
    write_csv(paired, output_dir / "paired_vlm_vs_classical.csv")
    write_csv(order_rows, output_dir / "nested_image_orders.csv")
    write_workbook(
        schedule,
        aggregate,
        paired,
        metric_rows,
        output_dir / "incremental_dataset_simulations.xlsx",
    )
    plot_curves(aggregate, output_dir)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_type": "repeated nested evaluation-subset simulation",
        "inference_repeated": False,
        "training_or_finetuning_performed": False,
        "repeats": args.repeats,
        "base_seed": args.seed,
        "vlm_methods": sorted(methods),
        "classical_pipeline": CLASSICAL_MODEL,
        "metrics": list(METRICS),
        "confidence_interval": (
            "Normal-approximation 95% Monte Carlo CI: mean +/- 1.96 * SD/sqrt(R)."
        ),
        "interpretation_warning": (
            "Changing the labeled evaluation subset size estimates metric and "
            "ranking stability. It is not a learning curve and does not show "
            "model training performance with fewer training examples because "
            "all evaluated models are frozen and pretrained."
        ),
        "datasets": [
            {
                "dataset": bundle.dataset,
                "display_name": bundle.display_name,
                "images": len(bundle.filenames),
                "approaches": len(bundle.approach_pipelines),
                "source_files": [
                    {"path": str(path.resolve()), "sha256": sha256(path)}
                    for path in bundle.source_paths
                ],
            }
            for bundle in bundles
        ],
        "schedule": schedule,
    }
    with (output_dir / "simulation_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(f"Finished. Results: {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
