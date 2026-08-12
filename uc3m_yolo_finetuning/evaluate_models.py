#!/usr/bin/env python3
"""Evaluate baseline and fine-tuned YOLO11x checkpoints with frozen FastPlateOCR."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent
DEFAULT_BASE = (
    REPOSITORY_ROOT
    / "yolo_results"
    / "morsetechlab_yolo11x"
    / "weights"
    / "license-plate-finetune-v1x.pt"
)
MODEL_NAME = "MorseTechLab YOLO11x License Plate"
MODEL_FILENAME = "license-plate-finetune-v1x.pt"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hardlink_checkpoint(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    os.link(source, destination)


def run(command: list[str], env: dict[str, str]) -> None:
    print("RUN " + " ".join(command), flush=True)
    subprocess.run(command, cwd=REPOSITORY_ROOT, env=env, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, default=SCRIPT_DIR / "prepared")
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument(
        "--checkpoints-root",
        type=Path,
        help=(
            "Read fine-tuned checkpoints from this experiment root while writing "
            "evaluation outputs under --output-root (default: --output-root)"
        ),
    )
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--sizes", type=int, nargs="*")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--only-baseline", action="store_true")
    args = parser.parse_args()

    prepared = args.prepared.resolve()
    output_root = args.output_root.resolve()
    checkpoints_root = (
        args.checkpoints_root.resolve() if args.checkpoints_root else output_root
    )
    manifest = load_json(prepared / "manifest.json")
    sizes = args.sizes or [int(value) for value in manifest["subset_sizes"]]
    if args.only_baseline:
        evaluation_sizes = [0]
    else:
        evaluation_sizes = sizes if args.skip_baseline else [0, *sizes]
    status_path = output_root / "evaluation_status.json"
    status = {
        "status": "running",
        "started_at_utc": utc_now(),
        "updated_at_utc": utc_now(),
        "requested_sizes": evaluation_sizes,
        "current_size": None,
        "completed_sizes": [],
        "error": None,
    }
    if status_path.is_file():
        previous = load_json(status_path)
        status["started_at_utc"] = previous.get("started_at_utc", status["started_at_utc"])
    atomic_json(status, status_path)

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["YOLO_CONFIG_DIR"] = str((SCRIPT_DIR / ".ultralytics").resolve())
    env["MPLCONFIGDIR"] = str((SCRIPT_DIR / ".matplotlib").resolve())
    env["TORCH_HOME"] = str((SCRIPT_DIR / ".torch").resolve())
    python = str(Path(sys.executable).resolve())

    try:
        for size in evaluation_sizes:
            eval_dir = output_root / "evaluation" / f"n{size:04d}"
            external_summary = (
                eval_dir
                / "yolo_ocr"
                / "fastplateocr_cct_s_v2_global"
                / "external_evaluation"
                / "external_validation_summary.json"
            )
            if external_summary.is_file():
                print(f"SKIP evaluation n={size}: report exists", flush=True)
                status["completed_sizes"].append(size)
                status["updated_at_utc"] = utc_now()
                atomic_json(status, status_path)
                continue

            checkpoint = (
                args.base_model.resolve()
                if size == 0
                else checkpoints_root / "training" / f"n{size:04d}" / "weights" / "best.pt"
            )
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing checkpoint for n={size}: {checkpoint}")
            status["current_size"] = size
            status["updated_at_utc"] = utc_now()
            atomic_json(status, status_path)
            print(f"START evaluation n={size}: {checkpoint}", flush=True)

            config_dir = eval_dir / "generated_configs"
            config_dir.mkdir(parents=True, exist_ok=True)
            model_csv = config_dir / "model.csv"
            model_csv.write_text(
                "Model,Training status,Can be fine-tuned,Model link\n"
                f"{MODEL_NAME},UC3M fine-tuning experiment,Yes,local checkpoint\n",
                encoding="utf-8",
            )
            yolo_root = eval_dir / "yolo"
            cached_checkpoint = yolo_root / "morsetechlab_yolo11x" / "weights" / MODEL_FILENAME
            hardlink_checkpoint(checkpoint, cached_checkpoint)
            yolo_config = {
                "models_csv": str(model_csv.resolve()),
                "data": {
                    "images_dir": str((prepared / "dataset" / "images" / "test").resolve()),
                    "ground_truth_manifest": str((prepared / "test_manifest.json").resolve()),
                    "filename_delimiter": "_",
                    "max_images": None,
                    "random_seed": 42,
                },
                "inference": {
                    "confidence_threshold": 0.25,
                    "iou_threshold": 0.45,
                    "image_size": 640,
                    "max_detections": 1000,
                    "device": "auto",
                    "half_precision": True,
                    "warmup": True,
                },
                "output": {
                    "results_dir": str(yolo_root.resolve()),
                    "weights_cache_dir": str(yolo_root.resolve()),
                    "save_annotated_images": False,
                    "annotated_jpeg_quality": 90,
                    "per_image_table_rows": 40,
                },
            }
            yolo_yaml = config_dir / "yolo.yaml"
            yolo_yaml.write_text(yaml.safe_dump(yolo_config, sort_keys=False), encoding="utf-8")
            run(
                [python, "-u", "run_yolo_analysis.py", "--config", str(yolo_yaml),
                 "--model", MODEL_NAME, "--skip-annotated-images"],
                env,
            )

            detector_label = (
                "MorseTechLab YOLO11x original"
                if size == 0
                else f"MorseTechLab YOLO11x UC3M fine-tuned N={size}"
            )
            ocr_root = eval_dir / "yolo_ocr"
            ocr_config = {
                "models_csv": str((REPOSITORY_ROOT / "license_plate_ocr_models.csv").resolve()),
                "data": {
                    "images_dir": str((prepared / "dataset" / "images" / "test").resolve()),
                    "ground_truth_manifest": str((prepared / "test_manifest.json").resolve()),
                    "filename_delimiter": "_",
                    "yolo_results_json": str(
                        (yolo_root / "morsetechlab_yolo11x" / "raw_results.json").resolve()
                    ),
                    "detector_name": detector_label,
                },
                "crop": {
                    "horizontal_padding_ratio": 0.08,
                    "vertical_padding_ratio": 0.15,
                    "jpeg_quality": 95,
                },
                "ocr": {"minimum_confidence": 0.0, "fastplateocr_device": "auto"},
                "output": {
                    "results_dir": str(ocr_root.resolve()),
                    "save_annotated_images": False,
                    "save_crop_contact_sheets": False,
                    "per_image_table_rows": 40,
                    "crops_per_contact_sheet": 30,
                    "model_assets_dir": str(
                        (
                            REPOSITORY_ROOT
                            / "yolo_results"
                            / "morsetechlab_yolo11x"
                            / "ocr_results"
                            / "model_assets"
                        ).resolve()
                    ),
                },
            }
            ocr_yaml = config_dir / "ocr.yaml"
            ocr_yaml.write_text(yaml.safe_dump(ocr_config, sort_keys=False), encoding="utf-8")
            run(
                [python, "-u", "run_yolo_ocr_analysis.py", "--config", str(ocr_yaml),
                 "--models", "fastplateocr_cct_s_v2_global", "--skip-annotated-images",
                 "--skip-contact-sheets"],
                env,
            )
            raw_ocr = ocr_root / "fastplateocr_cct_s_v2_global" / "raw_results.json"
            run(
                [python, "-u", "new_datasets_scripts/evaluate_pipeline.py",
                 "--results", str(raw_ocr), "--manifest", str(prepared / "test_manifest.json"),
                 "--output-dir", str(external_summary.parent), "--pipeline", "YOLO11x + OCR"],
                env,
            )
            status["completed_sizes"].append(size)
            status["current_size"] = None
            status["updated_at_utc"] = utc_now()
            atomic_json(status, status_path)
            print(f"COMPLETE evaluation n={size}", flush=True)
    except Exception as exc:
        status["status"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["updated_at_utc"] = utc_now()
        atomic_json(status, status_path)
        raise

    status["status"] = "complete"
    status["current_size"] = None
    status["updated_at_utc"] = utc_now()
    atomic_json(status, status_path)
    print("ALL EVALUATIONS COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
