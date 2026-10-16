#!/usr/bin/env python3
"""Evaluate the configured VLMs and YOLO11x+FastPlateOCR externally.

This is intentionally an orchestration-only script.  It creates dataset-
specific manifests and generated configuration files, then calls the existing
project entry points without modifying their source or their normal outputs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.external_datasets import (  # noqa: E402
    SUPPORTED_EXTERNAL_DATASETS,
    build_external_manifest,
    save_manifest,
)
from src.yolo_models import MODEL_REGISTRY  # noqa: E402


DEFAULT_OUTPUT_ROOT = REPOSITORY_ROOT / 'results/external/model_sweep'
YOLO_MODEL = "MorseTechLab YOLO11x License Plate"
YOLO_SLUG = MODEL_REGISTRY[YOLO_MODEL]["slug"]
FASTPLATEOCR_BACKEND = "fastplateocr_cct_s_v2_global"
ALL_STEPS = ("vlm", "yolo", "ocr", "compare")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate every configured VLM and MorseTechLab YOLO11x plus "
            "FastPlateOCR on OpenALPR-EU and the official UC3M-LP test split."
        )
    )
    parser.add_argument(
        "--dataset",
        action="append",
        choices=[*SUPPORTED_EXTERNAL_DATASETS, "all"],
        help="Dataset to run; repeat as needed (default: both datasets).",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=ALL_STEPS,
        default=list(ALL_STEPS),
        help="Stages to execute in order (default: all).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Result root (default: {DEFAULT_OUTPUT_ROOT.name}).",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        help="Deterministic per-dataset sample size for a smoke test.",
    )
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--vlm-model",
        action="append",
        help="Repeat to override the active model list in config.yaml.",
    )
    parser.add_argument(
        "--vlm-method",
        action="append",
        choices=["one_stage", "two_stage_count_conditioned"],
        help="Repeat to override the inference methods in config.yaml.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun selected stages even when their result set is complete.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write manifests/configs and print commands without inference.",
    )
    return parser.parse_args()


def selected_datasets(values: list[str] | None) -> list[str]:
    if not values or "all" in values:
        return list(SUPPORTED_EXTERNAL_DATASETS)
    return list(dict.fromkeys(values))


def resolve_from_repository(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (REPOSITORY_ROOT / path).resolve()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML object in {path}.")
    return value


def save_yaml(value: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            value,
            handle,
            allow_unicode=True,
            sort_keys=False,
            width=100,
        )


def save_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    for attempt in range(10):
        try:
            temporary_path.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(min(0.1 * (2**attempt), 2.0))


def display_command(command: list[str]) -> str:
    return subprocess.list2cmdline(command)


def execute(command: list[str], *, dry_run: bool) -> None:
    print(f"\n> {display_command(command)}", flush=True)
    if not dry_run:
        subprocess.run(command, cwd=REPOSITORY_ROOT, check=True)


def load_result_rows(path: Path) -> list[dict[str, Any]] | None:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        return None
    return value


def vlm_results_complete(
    path: Path,
    *,
    filenames: list[str],
    models: list[str],
    methods: list[str],
) -> bool:
    rows = load_result_rows(path)
    if rows is None:
        return False
    expected = {
        (model, method, filename)
        for model in models
        for method in methods
        for filename in filenames
    }
    actual = {
        (row.get("model"), row.get("method"), row.get("filename"))
        for row in rows
    }
    return actual == expected and len(rows) == len(expected)


def image_results_complete(path: Path, filenames: list[str]) -> bool:
    rows = load_result_rows(path)
    if rows is None:
        return False
    expected = set(filenames)
    actual = {row.get("filename") for row in rows}
    return actual == expected and len(rows) == len(expected)


def require_complete(path: Path, filenames: list[str], producing_step: str) -> None:
    if not image_results_complete(path, filenames):
        raise FileNotFoundError(
            f"Required complete result set {path} is unavailable. Include "
            f"the {producing_step!r} step or finish that stage first."
        )


def generated_configs(
    *,
    manifest: dict[str, Any],
    manifest_path: Path,
    dataset_root: Path,
    requested_models: list[str] | None,
    requested_methods: list[str] | None,
) -> tuple[dict[str, Path], list[str], list[str]]:
    config_dir = dataset_root / "generated_configs"
    images_dir = Path(manifest["images_dir"])

    vlm_config = load_yaml(REPOSITORY_ROOT / "configs/config.yaml")
    models = list(dict.fromkeys(requested_models or vlm_config.get("models") or []))
    methods = list(
        dict.fromkeys(
            requested_methods
            or vlm_config.get("inference", {}).get("methods")
            or ["one_stage"]
        )
    )
    if not models:
        raise ValueError("No active VLMs were found in config.yaml.")
    vlm_config["models"] = models
    vlm_config.setdefault("inference", {})["methods"] = methods
    vlm_config["data"] = {
        "images_dir": str(images_dir.resolve()),
        "ground_truth_manifest": str(manifest_path.resolve()),
        "filename_delimiter": "_",
        "max_images": None,
        "random_seed": int(manifest["random_seed"]),
    }
    vlm_config["output"] = {
        "results_dir": str((dataset_root / "vlm").resolve())
    }
    vlm_path = config_dir / "vlm.yaml"
    save_yaml(vlm_config, vlm_path)

    yolo_config = load_yaml(REPOSITORY_ROOT / "configs/yolo_config.yaml")
    yolo_config["data"] = {
        "images_dir": str(images_dir.resolve()),
        "ground_truth_manifest": str(manifest_path.resolve()),
        "filename_delimiter": "_",
        "max_images": None,
        "random_seed": int(manifest["random_seed"]),
    }
    yolo_config["output"].update(
        {
            "results_dir": str((dataset_root / "yolo").resolve()),
            "weights_cache_dir": str((REPOSITORY_ROOT / 'results/yolo').resolve()),
            "save_annotated_images": False,
        }
    )
    yolo_path = config_dir / "yolo.yaml"
    save_yaml(yolo_config, yolo_path)

    ocr_config = load_yaml(REPOSITORY_ROOT / "configs/yolo_ocr_config.yaml")
    ocr_config["data"] = {
        "images_dir": str(images_dir.resolve()),
        "ground_truth_manifest": str(manifest_path.resolve()),
        "filename_delimiter": "_",
        "yolo_results_json": str(
            (dataset_root / "yolo" / YOLO_SLUG / "raw_results.json").resolve()
        ),
        "detector_name": YOLO_MODEL,
    }
    ocr_config["output"].update(
        {
            "results_dir": str((dataset_root / "yolo_ocr").resolve()),
            "model_assets_dir": str(
                (
                    REPOSITORY_ROOT
                    / 'results/yolo'
                    / YOLO_SLUG
                    / "ocr_results"
                    / "model_assets"
                ).resolve()
            ),
            "save_annotated_images": False,
            "save_crop_contact_sheets": False,
            "vlm_summary_path": str(
                (dataset_root / "vlm" / "evaluation_summary.json").resolve()
            ),
        }
    )
    ocr_path = config_dir / "ocr.yaml"
    save_yaml(ocr_config, ocr_path)
    return {"vlm": vlm_path, "yolo": yolo_path, "ocr": ocr_path}, models, methods


def run_dataset(
    *,
    dataset: str,
    output_root: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    dataset_root = output_root / dataset
    manifest = build_external_manifest(
        dataset,
        repository_root=REPOSITORY_ROOT,
        uc3m_split="test",
        max_images=args.max_images,
        random_seed=args.random_seed,
    )
    manifest_path = dataset_root / "manifest.json"
    save_manifest(manifest, manifest_path)
    configs, models, methods = generated_configs(
        manifest=manifest,
        manifest_path=manifest_path,
        dataset_root=dataset_root,
        requested_models=args.vlm_model,
        requested_methods=args.vlm_method,
    )
    filenames = [record["filename"] for record in manifest["records"]]
    steps = list(dict.fromkeys(args.steps))
    python = sys.executable

    print(
        f"\n{'=' * 72}\n"
        f"{dataset}: {manifest['image_count']} images, {manifest['plate_count']} plates\n"
        f"VLMs: {', '.join(models)}\n"
        f"Methods: {', '.join(methods)}\n"
        f"YOLO/OCR: {YOLO_MODEL} + {FASTPLATEOCR_BACKEND}\n"
        f"Results: {dataset_root}\n"
        f"{'=' * 72}",
        flush=True,
    )

    vlm_raw = dataset_root / "vlm" / "raw_results.json"
    if "vlm" in steps:
        complete = vlm_results_complete(
            vlm_raw,
            filenames=filenames,
            models=models,
            methods=methods,
        )
        if complete and not args.force and not args.dry_run:
            print(f"\n[VLM] Complete result set exists; skipping {vlm_raw}", flush=True)
        else:
            vlm_command = [
                python,
                str(REPOSITORY_ROOT / "scripts/external" / "run_vlm_resumable.py"),
                "--config",
                str(configs["vlm"]),
            ]
            if args.force:
                vlm_command.append("--force")
            execute(vlm_command, dry_run=args.dry_run)

    yolo_raw = dataset_root / "yolo" / YOLO_SLUG / "raw_results.json"
    if "yolo" in steps:
        complete = image_results_complete(yolo_raw, filenames)
        if complete and not args.force and not args.dry_run:
            print(f"\n[YOLO] Complete result set exists; skipping {yolo_raw}", flush=True)
        else:
            execute(
                [
                    python,
                    str(REPOSITORY_ROOT / "scripts" / "run_yolo_analysis.py"),
                    "--config",
                    str(configs["yolo"]),
                    "--model",
                    YOLO_MODEL,
                    "--skip-annotated-images",
                ],
                dry_run=args.dry_run,
            )

    ocr_raw = dataset_root / "yolo_ocr" / FASTPLATEOCR_BACKEND / "raw_results.json"
    if "ocr" in steps:
        if not args.dry_run:
            require_complete(yolo_raw, filenames, "yolo")
        complete = image_results_complete(ocr_raw, filenames)
        if complete and not args.force and not args.dry_run:
            print(f"\n[OCR] Complete result set exists; skipping {ocr_raw}", flush=True)
        else:
            execute(
                [
                    python,
                    str(REPOSITORY_ROOT / "scripts" / "run_yolo_ocr_analysis.py"),
                    "--config",
                    str(configs["ocr"]),
                    "--models",
                    FASTPLATEOCR_BACKEND,
                    "--skip-annotated-images",
                    "--skip-contact-sheets",
                ],
                dry_run=args.dry_run,
            )
        execute(
            [
                python,
                str(
                    REPOSITORY_ROOT
                    / "scripts/external"
                    / "evaluate_pipeline.py"
                ),
                "--results",
                str(ocr_raw),
                "--manifest",
                str(manifest_path),
                "--output-dir",
                str(
                    dataset_root
                    / "yolo_ocr"
                    / FASTPLATEOCR_BACKEND
                    / "external_evaluation"
                ),
                "--pipeline",
                "YOLO + OCR",
            ],
            dry_run=args.dry_run,
        )

    comparison_dir = dataset_root / "comparison"
    prepared_vlm_results = (
        comparison_dir / "vlm_method_qualified_raw_results.json"
    )
    merged_results = comparison_dir / "all_vlm_vs_yolo_ocr_raw_results.json"
    if "compare" in steps:
        if not args.dry_run:
            if not vlm_results_complete(
                vlm_raw,
                filenames=filenames,
                models=models,
                methods=methods,
            ):
                raise FileNotFoundError(
                    f"Complete VLM results are required at {vlm_raw}."
                )
            require_complete(ocr_raw, filenames, "ocr")
        execute(
            [
                python,
                str(
                    REPOSITORY_ROOT
                    / "scripts/external"
                    / "prepare_vlm_merge_input.py"
                ),
                "--input",
                str(vlm_raw),
                "--output",
                str(prepared_vlm_results),
            ],
            dry_run=args.dry_run,
        )
        execute(
            [
                python,
                str(REPOSITORY_ROOT / "scripts" / "merge_vlm_yolo_results.py"),
                "--vlm-results",
                str(prepared_vlm_results),
                "--ocr-results-dir",
                str(dataset_root / "yolo_ocr"),
                "--dataset-dir",
                str(manifest["images_dir"]),
                "--ground-truth-manifest",
                str(manifest_path),
                "--output-dir",
                str(comparison_dir),
            ],
            dry_run=args.dry_run,
        )
        execute(
            [
                python,
                str(REPOSITORY_ROOT / "scripts" / "evaluate_external_validation.py"),
                "--results",
                str(merged_results),
                "--manifest",
                str(manifest_path),
                "--output-dir",
                str(comparison_dir),
            ],
            dry_run=args.dry_run,
        )

    return {
        "dataset": dataset,
        "dataset_root": str(dataset_root),
        "manifest": str(manifest_path),
        "image_count": manifest["image_count"],
        "plate_count": manifest["plate_count"],
        "fully_readable_plate_count": manifest["fully_readable_plate_count"],
        "masked_plate_count": manifest["masked_plate_count"],
        "vlm_models": models,
        "vlm_methods": methods,
        "yolo_model": YOLO_MODEL,
        "ocr_backend": FASTPLATEOCR_BACKEND,
        "steps": steps,
    }


def main() -> int:
    args = parse_args()
    if args.max_images is not None and args.max_images <= 0:
        raise ValueError("--max-images must be a positive integer.")
    output_root = resolve_from_repository(args.output_root)
    run_record: dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(REPOSITORY_ROOT),
        "output_root": str(output_root),
        "dry_run": args.dry_run,
        "force": args.force,
        "max_images": args.max_images,
        "random_seed": args.random_seed,
        "datasets": [],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    save_json(run_record, output_root / "run_manifest.json")

    for dataset in selected_datasets(args.dataset):
        record = run_dataset(dataset=dataset, output_root=output_root, args=args)
        run_record["datasets"].append(record)
        save_json(run_record, output_root / "run_manifest.json")

    run_record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_json(run_record, output_root / "run_manifest.json")
    print(f"\nFinished requested stages. Results root: {output_root}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Completed result files were left in place.", file=sys.stderr)
        raise SystemExit(130)
