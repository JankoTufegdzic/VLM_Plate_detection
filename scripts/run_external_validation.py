#!/usr/bin/env python3
"""Run the reproducible VLM versus YOLO11x+OCR external validation."""

from __future__ import annotations

# Support direct execution from the repository root: python scripts/<name>.py
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from scripts.prepare_external_validation import selected_datasets
from src.external_datasets import (
    SUPPORTED_EXTERNAL_DATASETS,
    build_external_manifest,
    save_manifest,
)
from src.yolo_models import MODEL_REGISTRY


DEFAULT_YOLO_MODEL = "MorseTechLab YOLO11x License Plate"
ALL_STEPS = ("vlm", "yolo", "ocr", "compare")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run VLM and frozen YOLO11x+OCR inference on OpenALPR-EU and "
            "the official UC3M-LP test split, then create common reports."
        )
    )
    parser.add_argument(
        "--dataset",
        action="append",
        choices=[*SUPPORTED_EXTERNAL_DATASETS, "all"],
        help="Dataset to run; repeat as needed (default: all).",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=ALL_STEPS,
        default=list(ALL_STEPS),
        help="Stages to execute in order (default: all stages).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path('results/external/validation'),
    )
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--vlm-model",
        action="append",
        help="Ollama model tag; repeat to override config.yaml models.",
    )
    parser.add_argument(
        "--vlm-method",
        action="append",
        choices=["one_stage", "two_stage_count_conditioned"],
        help="Repeat to override the VLM methods in config.yaml.",
    )
    parser.add_argument(
        "--yolo-model",
        default=DEFAULT_YOLO_MODEL,
        help=f"Exact YOLO CSV model name (default: {DEFAULT_YOLO_MODEL}).",
    )
    parser.add_argument(
        "--ocr-model",
        action="append",
        help="OCR backend ID; repeat to override the OCR model CSV.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare manifests/configs and print commands without inference.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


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


def display_command(command: list[str]) -> str:
    return subprocess.list2cmdline(command)


def execute(command: list[str], *, dry_run: bool) -> None:
    print(f"\n> {display_command(command)}", flush=True)
    if not dry_run:
        subprocess.run(command, check=True)


def manifest_path_for(
    output_root: Path,
    dataset: str,
    manifest: dict[str, Any],
    random_seed: int,
) -> Path:
    suffix = (
        f"_n{manifest['image_count']}_seed{random_seed}"
        if manifest["image_count"]
        != manifest["complete_split_image_count"]
        else ""
    )
    return output_root / "manifests" / f"{dataset}{suffix}.json"


def create_configs(
    *,
    repository_root: Path,
    dataset: str,
    manifest_path: Path,
    manifest: dict[str, Any],
    result_root: Path,
    vlm_models: list[str] | None,
    vlm_methods: list[str] | None,
    yolo_model: str,
) -> dict[str, Path]:
    config_dir = result_root / "generated_configs"
    images_dir = Path(manifest["images_dir"])

    vlm_config = load_yaml(repository_root / "configs/config.yaml")
    if vlm_models:
        vlm_config["models"] = list(dict.fromkeys(vlm_models))
    if vlm_methods:
        vlm_config.setdefault("inference", {})["methods"] = list(
            dict.fromkeys(vlm_methods)
        )
    vlm_config["data"] = {
        "images_dir": str(images_dir),
        "ground_truth_manifest": str(manifest_path.resolve()),
        "filename_delimiter": "_",
        "max_images": None,
        "random_seed": int(manifest["random_seed"]),
    }
    vlm_config["output"] = {
        "results_dir": str((result_root / "vlm").resolve())
    }
    vlm_path = config_dir / "vlm.yaml"
    save_yaml(vlm_config, vlm_path)

    yolo_config = load_yaml(repository_root / "configs/yolo_config.yaml")
    yolo_config["data"] = {
        "images_dir": str(images_dir),
        "ground_truth_manifest": str(manifest_path.resolve()),
        "filename_delimiter": "_",
        "max_images": None,
        "random_seed": int(manifest["random_seed"]),
    }
    yolo_config["output"].update(
        {
            "results_dir": str((result_root / "yolo").resolve()),
            "weights_cache_dir": str(
                (repository_root / 'results/yolo').resolve()
            ),
            "save_annotated_images": False,
        }
    )
    yolo_path = config_dir / "yolo.yaml"
    save_yaml(yolo_config, yolo_path)

    yolo_slug = MODEL_REGISTRY[yolo_model]["slug"]
    ocr_config = load_yaml(repository_root / "configs/yolo_ocr_config.yaml")
    ocr_config["data"] = {
        "images_dir": str(images_dir),
        "ground_truth_manifest": str(manifest_path.resolve()),
        "filename_delimiter": "_",
        "yolo_results_json": str(
            (
                result_root
                / "yolo"
                / yolo_slug
                / "raw_results.json"
            ).resolve()
        ),
        "detector_name": yolo_model,
    }
    ocr_config["output"].update(
        {
            "results_dir": str((result_root / "yolo_ocr").resolve()),
            "model_assets_dir": str(
                (
                    repository_root
                    / 'results/yolo'
                    / "morsetechlab_yolo11x"
                    / "ocr_results"
                    / "model_assets"
                ).resolve()
            ),
            "save_annotated_images": False,
            "save_crop_contact_sheets": False,
            "vlm_summary_path": str(
                (result_root / "vlm" / "evaluation_summary.json").resolve()
            ),
        }
    )
    ocr_path = config_dir / "ocr.yaml"
    save_yaml(ocr_config, ocr_path)
    return {"vlm": vlm_path, "yolo": yolo_path, "ocr": ocr_path}


def require_file(path: Path, producing_step: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required input {path} does not exist. Include the "
            f"{producing_step!r} step or complete it first."
        )


def main() -> int:
    args = parse_args()
    repository_root = Path(__file__).resolve().parents[1]
    output_root = args.output_root.resolve()
    python = sys.executable
    steps = list(dict.fromkeys(args.steps))
    if args.yolo_model not in MODEL_REGISTRY:
        supported = ", ".join(MODEL_REGISTRY)
        raise ValueError(
            f"Unknown YOLO model {args.yolo_model!r}. Supported: {supported}"
        )
    yolo_slug = MODEL_REGISTRY[args.yolo_model]["slug"]

    for dataset in selected_datasets(args.dataset):
        manifest = build_external_manifest(
            dataset,
            repository_root=repository_root,
            uc3m_split="test",
            max_images=args.max_images,
            random_seed=args.random_seed,
        )
        manifest_path = manifest_path_for(
            output_root, dataset, manifest, args.random_seed
        )
        save_manifest(manifest, manifest_path)
        result_root = output_root / "results" / manifest_path.stem
        configs = create_configs(
            repository_root=repository_root,
            dataset=dataset,
            manifest_path=manifest_path,
            manifest=manifest,
            result_root=result_root,
            vlm_models=args.vlm_model,
            vlm_methods=args.vlm_method,
            yolo_model=args.yolo_model,
        )
        print(
            f"\n{'=' * 72}\n"
            f"{dataset}: {manifest['image_count']} images, "
            f"{manifest['plate_count']} plates\n"
            f"Manifest: {manifest_path}\n"
            f"Results:  {result_root}\n"
            f"{'=' * 72}",
            flush=True,
        )

        if "vlm" in steps:
            execute(
                [
                    python,
                    str(repository_root / "scripts" / "run_detection.py"),
                    "--config",
                    str(configs["vlm"]),
                ],
                dry_run=args.dry_run,
            )

        if "yolo" in steps:
            execute(
                [
                    python,
                    str(repository_root / "scripts" / "run_yolo_analysis.py"),
                    "--config",
                    str(configs["yolo"]),
                    "--model",
                    args.yolo_model,
                    "--skip-annotated-images",
                ],
                dry_run=args.dry_run,
            )

        yolo_results = (
            result_root
            / "yolo"
            / yolo_slug
            / "raw_results.json"
        )
        if "ocr" in steps:
            if not args.dry_run:
                require_file(yolo_results, "yolo")
            ocr_command = [
                python,
                str(repository_root / "scripts" / "run_yolo_ocr_analysis.py"),
                "--config",
                str(configs["ocr"]),
                "--skip-annotated-images",
                "--skip-contact-sheets",
            ]
            if args.ocr_model:
                ocr_command.extend(["--models", *args.ocr_model])
            execute(ocr_command, dry_run=args.dry_run)

        vlm_results = result_root / "vlm" / "raw_results.json"
        ocr_results_dir = result_root / "yolo_ocr"
        comparison_dir = result_root / "comparison"
        merged_results = (
            comparison_dir / "all_vlm_vs_yolo_ocr_raw_results.json"
        )
        if "compare" in steps:
            if not args.dry_run:
                require_file(vlm_results, "vlm")
                if not list(ocr_results_dir.glob("*/raw_results.json")):
                    raise FileNotFoundError(
                        f"No OCR raw results found in {ocr_results_dir}. "
                        "Include the 'ocr' step or complete it first."
                    )
            execute(
                [
                    python,
                    str(repository_root / "scripts" / "merge_vlm_yolo_results.py"),
                    "--vlm-results",
                    str(vlm_results),
                    "--ocr-results-dir",
                    str(ocr_results_dir),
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
                    str(repository_root / "scripts" / "evaluate_external_validation.py"),
                    "--results",
                    str(merged_results),
                    "--manifest",
                    str(manifest_path),
                    "--output-dir",
                    str(comparison_dir),
                ],
                dry_run=args.dry_run,
            )

    run_record = {
        "datasets": selected_datasets(args.dataset),
        "steps": steps,
        "max_images": args.max_images,
        "random_seed": args.random_seed,
        "vlm_models": args.vlm_model,
        "vlm_methods": args.vlm_method,
        "yolo_model": args.yolo_model,
        "ocr_models": args.ocr_model,
        "dry_run": args.dry_run,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "last_external_run.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(run_record, handle, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
