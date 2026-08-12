#!/usr/bin/env python3
"""Repeat inference for every paper checkpoint and report mean ± sample SD."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent
DEFAULT_PREPARED = SCRIPT_DIR / "prepared"
DEFAULT_CHECKPOINTS_ROOT = SCRIPT_DIR / "results"
DEFAULT_OUTPUT = SCRIPT_DIR / "repeated_detection_results"
DEFAULT_BASE_MODEL = (
    REPOSITORY_ROOT
    / "yolo_results"
    / "morsetechlab_yolo11x"
    / "weights"
    / "license-plate-finetune-v1x.pt"
)

# Metrics reported in the paper's UC3M annotation-budget tables, plus inference
# time. Proportions are converted to the paper's 0--100 percentage scale.
METRICS = {
    "plate_count_accuracy": ("CA (%)", 100.0, 2),
    "mean_plate_count_error": ("MAE", 1.0, 4),
    "known_character_recall": ("KCR (%)", 100.0, 2),
    "masked_pattern_compatible_rate": ("MPC (%)", 100.0, 2),
    "localization_precision_iou50": ("Precision@0.50 (%)", 100.0, 2),
    "localization_recall_iou50": ("Recall@0.50 (%)", 100.0, 2),
    "localization_f1_iou50": ("F1@0.50 (%)", 100.0, 2),
    "localization_ap50": ("AP50 (%)", 100.0, 2),
    "mean_matched_iou": ("Mean matched IoU (%)", 100.0, 2),
    "mean_elapsed_seconds": ("Time (s/image)", 1.0, 4),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def append_log(path: Path, message: str) -> None:
    timestamped = f"[{utc_now()}] {message}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as handle:
        handle.write(timestamped)
    print(timestamped, end="", flush=True)


def run_command(command: list[str], log_path: Path, env: dict[str, str]) -> None:
    append_log(log_path, "RUN " + subprocess.list2cmdline(command))
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        subprocess.run(
            command,
            cwd=REPOSITORY_ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def optional_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def annotated_plate_count(manifest: dict[str, Any], size: int) -> int:
    if size == 0:
        return 0
    identifiers = manifest["nested_training_order"][:size]
    return sum(
        int(manifest["records"][f"train/{identifier}"]["plate_count"])
        for identifier in identifiers
    )


def collect_repeat_rows(
    output_root: Path,
    repeats: int,
    prepared_manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for repeat in range(1, repeats + 1):
        source_path = (
            output_root
            / "runs"
            / f"repeat_{repeat:02d}"
            / "aggregate"
            / "yolo_learning_curve.csv"
        )
        if not source_path.is_file():
            continue
        with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for source in csv.DictReader(handle):
                size = int(source["training_images"])
                row: dict[str, Any] = {
                    "repeat": repeat,
                    "training_images": size,
                    "annotated_plates": annotated_plate_count(prepared_manifest, size),
                }
                for metric in METRICS:
                    row[metric] = optional_float(source.get(metric))
                rows.append(row)
    return sorted(rows, key=lambda row: (int(row["training_images"]), int(row["repeat"])))


def summarize(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    numeric_rows: list[dict[str, Any]] = []
    paper_rows: list[dict[str, Any]] = []
    sizes = sorted({int(row["training_images"]) for row in rows})
    for size in sizes:
        group = [row for row in rows if int(row["training_images"]) == size]
        numeric: dict[str, Any] = {
            "training_images": size,
            "annotated_plates": group[0]["annotated_plates"],
            "completed_repeats": len(group),
        }
        paper: dict[str, Any] = {
            "Training images": size,
            "Annotated plates": group[0]["annotated_plates"],
            "Completed repeats": len(group),
        }
        for metric, (label, scale, digits) in METRICS.items():
            values = [
                float(row[metric]) * scale
                for row in group
                if row.get(metric) is not None
            ]
            mean = statistics.fmean(values) if values else None
            sd = statistics.stdev(values) if len(values) >= 2 else None
            formatted = (
                "N/A"
                if mean is None
                else (
                    f"{mean:.{digits}f} ± {sd:.{digits}f}"
                    if sd is not None
                    else f"{mean:.{digits}f} ± N/A"
                )
            )
            numeric[f"{metric}_n"] = len(values)
            numeric[f"{metric}_mean"] = mean
            numeric[f"{metric}_sample_sd"] = sd
            numeric[f"{metric}_mean_pm_sd"] = formatted
            paper[label] = formatted
        numeric_rows.append(numeric)
        paper_rows.append(paper)
    return numeric_rows, paper_rows


def write_workbook(
    path: Path,
    repeat_rows: list[dict[str, Any]],
    numeric_rows: list[dict[str, Any]],
    paper_rows: list[dict[str, Any]],
) -> None:
    from openpyxl import Workbook

    workbook = Workbook()
    for index, (title, rows) in enumerate(
        (
            ("Repeat metrics", repeat_rows),
            ("Mean and sample SD", numeric_rows),
            ("Paper table", paper_rows),
        )
    ):
        sheet = workbook.active if index == 0 else workbook.create_sheet()
        sheet.title = title
        if rows:
            sheet.append(list(rows[0]))
            for row in rows:
                sheet.append(list(row.values()))
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def aggregate_results(
    output_root: Path,
    repeats: int,
    prepared_manifest: dict[str, Any],
) -> int:
    repeat_rows = collect_repeat_rows(output_root, repeats, prepared_manifest)
    if not repeat_rows:
        return 0
    numeric_rows, paper_rows = summarize(repeat_rows)
    aggregate_dir = output_root / "aggregate"
    write_csv(aggregate_dir / "repeat_metrics.csv", repeat_rows)
    write_csv(aggregate_dir / "detection_metrics_statistics.csv", numeric_rows)
    write_csv(aggregate_dir / "detection_metrics_mean_sd.csv", paper_rows)
    atomic_json(
        {
            "generated_at_utc": utc_now(),
            "statistic": "Arithmetic mean ± sample standard deviation (N-1 denominator).",
            "percentage_note": (
                "Accuracy, recall, rate, AP, and IoU metrics are on the 0--100 scale."
            ),
            "results": numeric_rows,
        },
        aggregate_dir / "detection_metrics_mean_sd.json",
    )
    write_workbook(
        aggregate_dir / "detection_metrics_mean_sd.xlsx",
        repeat_rows,
        numeric_rows,
        paper_rows,
    )
    return len(repeat_rows)


def repeat_commands(
    repeat_dir: Path,
    prepared: Path,
    checkpoints_root: Path,
    base_model: Path,
    sizes: list[int],
) -> list[list[str]]:
    python = str(Path(sys.executable).resolve())
    evaluate = [
        python,
        "-u",
        str(SCRIPT_DIR / "evaluate_models.py"),
        "--prepared",
        str(prepared),
        "--checkpoints-root",
        str(checkpoints_root),
        "--base-model",
        str(base_model),
        "--output-root",
        str(repeat_dir),
        "--sizes",
        *(str(size) for size in sizes),
    ]
    aggregate = [
        python,
        "-u",
        str(SCRIPT_DIR / "aggregate_results.py"),
        "--output-root",
        str(repeat_dir),
    ]
    return [evaluate, aggregate]


def repeat_complete(repeat_dir: Path, expected_sizes: list[int]) -> bool:
    status_path = repeat_dir / "evaluation_status.json"
    curve_path = repeat_dir / "aggregate" / "yolo_learning_curve.csv"
    if not status_path.is_file() or not curve_path.is_file():
        return False
    status = load_json(status_path)
    return status.get("status") == "complete" and sorted(
        int(value) for value in status.get("completed_sizes", [])
    ) == sorted([0, *expected_sizes])


def validate_checkpoints(
    checkpoints_root: Path,
    base_model: Path,
    sizes: list[int],
) -> dict[str, str]:
    paths = {"0": base_model}
    paths.update(
        {
            str(size): checkpoints_root / "training" / f"n{size:04d}" / "weights" / "best.pt"
            for size in sizes
        }
    )
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing paper checkpoint(s):\n" + "\n".join(missing))
    return {size: sha256(path) for size, path in paths.items()}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Repeat detection/OCR evaluation for the already-trained UC3M paper "
            "checkpoints. This script never trains or fine-tunes a model."
        )
    )
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--sizes", type=int, nargs="*")
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--checkpoints-root", type=Path, default=DEFAULT_CHECKPOINTS_ROOT)
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    prepared = args.prepared.resolve()
    checkpoints_root = args.checkpoints_root.resolve()
    base_model = args.base_model.resolve()
    output_root = args.output_root.resolve()
    prepared_manifest_path = prepared / "manifest.json"
    if not prepared_manifest_path.is_file():
        raise FileNotFoundError(prepared_manifest_path)
    prepared_manifest = load_json(prepared_manifest_path)
    available_sizes = [int(value) for value in prepared_manifest["subset_sizes"]]
    sizes = args.sizes or available_sizes
    unknown = sorted(set(sizes) - set(available_sizes))
    if unknown:
        parser.error(f"--sizes contains values absent from the prepared manifest: {unknown}")

    commands = [
        repeat_commands(
            output_root / "runs" / f"repeat_{repeat:02d}",
            prepared,
            checkpoints_root,
            base_model,
            sizes,
        )
        for repeat in range(1, args.repeats + 1)
    ]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "repeats": args.repeats,
                    "sizes": [0, *sizes],
                    "inference_only": True,
                    "commands": commands,
                    "aggregate_output": str(output_root / "aggregate"),
                },
                indent=2,
            )
        )
        return 0

    manifest_path = output_root / "repeated_detection_manifest.json"
    if args.aggregate_only:
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        saved = load_json(manifest_path)
        count = aggregate_results(output_root, int(saved["repeats"]), prepared_manifest)
        print(f"Aggregated {count} repeat/checkpoint rows into {output_root / 'aggregate'}")
        return 0

    checkpoint_hashes = validate_checkpoints(checkpoints_root, base_model, sizes)
    settings = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "inference_only": True,
        "repeats": args.repeats,
        "sizes": sizes,
        "prepared": str(prepared),
        "checkpoints_root": str(checkpoints_root),
        "base_model": str(base_model),
        "checkpoint_sha256": checkpoint_hashes,
    }
    if manifest_path.is_file():
        saved = load_json(manifest_path)
        comparable = {key: value for key, value in settings.items() if key != "created_at_utc"}
        if {key: saved.get(key) for key in comparable} != comparable:
            raise RuntimeError(
                f"{output_root} contains results with different settings; "
                "choose another --output-root"
            )
        settings["created_at_utc"] = saved.get("created_at_utc", settings["created_at_utc"])
    atomic_json(settings, manifest_path)

    status_path = output_root / "repeated_detection_status.json"
    log_path = output_root / "repeated_detection.log"
    status = {
        "status": "running",
        "started_at_utc": utc_now(),
        "updated_at_utc": utc_now(),
        "current_repeat": None,
        "completed_repeats": [],
        "error": None,
        "pid": os.getpid(),
    }
    if status_path.is_file():
        old_status = load_json(status_path)
        status["started_at_utc"] = old_status.get("started_at_utc", status["started_at_utc"])
    atomic_json(status, status_path)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"

    try:
        for repeat, repeat_command_list in enumerate(commands, start=1):
            repeat_dir = output_root / "runs" / f"repeat_{repeat:02d}"
            if repeat_complete(repeat_dir, sizes):
                append_log(log_path, f"SKIP repeat {repeat}: already complete")
            else:
                status["current_repeat"] = repeat
                status["updated_at_utc"] = utc_now()
                atomic_json(status, status_path)
                append_log(log_path, f"START detection repeat {repeat}/{args.repeats}")
                for command in repeat_command_list:
                    run_command(command, log_path, env)
                append_log(log_path, f"COMPLETE detection repeat {repeat}/{args.repeats}")
            status["completed_repeats"] = [
                index
                for index in range(1, args.repeats + 1)
                if repeat_complete(output_root / "runs" / f"repeat_{index:02d}", sizes)
            ]
            status["current_repeat"] = None
            status["updated_at_utc"] = utc_now()
            atomic_json(status, status_path)
            aggregate_results(output_root, args.repeats, prepared_manifest)

        status["status"] = "complete"
        status["updated_at_utc"] = utc_now()
        atomic_json(status, status_path)
        append_log(log_path, f"ALL {args.repeats} DETECTION REPEATS COMPLETE")
        return 0
    except Exception as exc:
        status["status"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["updated_at_utc"] = utc_now()
        atomic_json(status, status_path)
        aggregate_results(output_root, args.repeats, prepared_manifest)
        append_log(log_path, f"REPEATED DETECTION FAILED: {status['error']}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
