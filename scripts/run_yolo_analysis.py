#!/usr/bin/env python3
"""Run inference-only YOLO license-plate detection and create reports."""

from __future__ import annotations

# Support direct execution from the repository root: python scripts/<name>.py
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import json
import os
import platform
import random
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from src.utils import (
    count_plates,
    dataset_images_and_ground_truth,
)
from src.yolo_evaluator import evaluate_yolo
from src.yolo_models import (
    choose_plate_class_ids,
    download_file,
    load_selected_models,
    sha256_file,
)
from src.yolo_report import (
    annotate_image,
    save_comparison_reports,
    save_model_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inference-only evaluation of the YOLO models listed in "
            "license_plate_yolo_models.csv."
        )
    )
    parser.add_argument(
        "--config",
        default='configs/yolo_config.yaml',
        help="YOLO analysis configuration file (default: yolo_config.yaml).",
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        help=(
            "Run only this exact CSV model name. Repeat for multiple models. "
            "The default is every model in the CSV."
        ),
    )
    parser.add_argument(
        "--max-images",
        type=int,
        help="Override data.max_images for a quick reproducible run.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore saved raw results and run every selected image again.",
    )
    parser.add_argument(
        "--skip-annotated-images",
        action="store_true",
        help="Do not create annotated output images for this run.",
    )
    return parser.parse_args()


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_json(data: Any, path: str | Path) -> None:
    """Save JSON through a temporary file so interrupted runs remain valid."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    # Windows briefly locks files being scanned/read by another process.
    # Retrying preserves atomic writes without making that transient state
    # fatal to a long experiment.
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.1)


def output_image_name(image_path: Path) -> str:
    """Avoid collisions when JPG and PNG inputs have the same stem."""
    return f"{image_path.stem}__{image_path.suffix[1:].lower()}.jpg"


def select_images(
    available_images: list[Path],
    max_images: int | None,
    random_seed: int,
) -> tuple[list[Path], str]:
    all_images = sorted(available_images, key=lambda path: path.name)
    if (
        max_images is not None
        and max_images > 0
        and max_images < len(all_images)
    ):
        selected = random.Random(random_seed).sample(all_images, max_images)
        selected.sort(key=lambda path: path.name)
        return selected, f"random sample with seed {random_seed}"
    return all_images, "all images"


def names_as_dict(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(index): str(name) for index, name in names.items()}
    return {index: str(name) for index, name in enumerate(names)}


def cuda_synchronize(torch_module: Any, device: str | int) -> None:
    if device != "cpu" and torch_module.cuda.is_available():
        torch_module.cuda.synchronize()


def infer_one(
    model: Any,
    torch_module: Any,
    image_path: Path,
    *,
    model_metadata: dict[str, Any],
    plate_class_ids: set[int],
    class_names: dict[int, str],
    inference_cfg: dict[str, Any],
    device: str | int,
    half_precision: bool,
    backend: str,
) -> dict[str, Any]:
    """Run one timed prediction and retain license-plate-class boxes."""
    result: dict[str, Any] = {
        "filename": image_path.name,
        "model": model_metadata["name"],
        "model_slug": model_metadata["slug"],
        "detections": [],
        "detected_plate_count": 0,
        "raw_detection_count": 0,
        "raw_class_counts": {},
        "elapsed_seconds": None,
        "speed_ms": {},
        "annotated_image": None,
        "error": None,
    }
    try:
        cuda_synchronize(torch_module, device)
        started = time.perf_counter()
        if backend == "legacy_yolov5":
            prediction = model(
                str(image_path),
                size=int(inference_cfg["image_size"]),
            )
        else:
            predictions = model.predict(
                source=str(image_path),
                conf=float(inference_cfg["confidence_threshold"]),
                iou=float(inference_cfg["iou_threshold"]),
                imgsz=int(inference_cfg["image_size"]),
                max_det=int(inference_cfg["max_detections"]),
                device=device,
                half=half_precision,
                verbose=False,
                save=False,
            )
            prediction = predictions[0]
        cuda_synchronize(torch_module, device)
        elapsed = time.perf_counter() - started
        result["elapsed_seconds"] = round(elapsed, 6)
        if backend == "legacy_yolov5":
            timings = list(getattr(prediction, "t", ()) or ())
            result["speed_ms"] = {
                key: round(float(value), 6)
                for key, value in zip(
                    ("preprocess", "inference", "postprocess"), timings
                )
            }
            tensor = prediction.pred[0]
            boxes = tensor[:, :4].detach().cpu().tolist()
            confidences = tensor[:, 4].detach().cpu().tolist()
            classes = [
                int(value) for value in tensor[:, 5].detach().cpu().tolist()
            ]
            with Image.open(image_path) as source_image:
                width, height = source_image.size
        else:
            result["speed_ms"] = {
                key: round(float(value), 6)
                for key, value in (prediction.speed or {}).items()
            }
            if prediction.boxes is None:
                return result
            boxes = prediction.boxes.xyxy.detach().cpu().tolist()
            confidences = prediction.boxes.conf.detach().cpu().tolist()
            classes = [
                int(value)
                for value in prediction.boxes.cls.detach().cpu().tolist()
            ]
            height, width = prediction.orig_shape
        raw_class_counts = Counter(
            class_names.get(class_id, str(class_id)) for class_id in classes
        )
        result["raw_detection_count"] = len(boxes)
        result["raw_class_counts"] = dict(
            sorted(raw_class_counts.items(), key=lambda item: item[0])
        )

        detections: list[dict[str, Any]] = []
        for xyxy, confidence, class_id in zip(
            boxes, confidences, classes
        ):
            if class_id not in plate_class_ids:
                continue
            x1, y1, x2, y2 = [float(value) for value in xyxy]
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": class_names.get(class_id, str(class_id)),
                    "confidence": round(float(confidence), 6),
                    "xyxy": [
                        round(x1, 3),
                        round(y1, 3),
                        round(x2, 3),
                        round(y2, 3),
                    ],
                    "box_area_ratio": round(
                        max(0.0, x2 - x1)
                        * max(0.0, y2 - y1)
                        / (width * height),
                        8,
                    ),
                }
            )
        result["detections"] = detections
        result["detected_plate_count"] = len(detections)
    except Exception as exc:  # noqa: BLE001 - preserve remaining experiment
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def print_summary(summary: dict[str, Any]) -> None:
    print()
    print("-" * 76, flush=True)
    print(f"RESULTS: {summary['model']}", flush=True)
    print("-" * 76, flush=True)
    print(
        f"Images: {summary['n_images']} | "
        f"errors: {summary['n_errors']} | "
        f"count accuracy: {summary['plate_count_accuracy']:.2%}",
        flush=True,
    )
    print(
        f"GT/detected plates: {summary['ground_truth_plate_count']}/"
        f"{summary['detected_plate_count']} | "
        f"count MAE: {summary['mean_plate_count_error']:.4f} | "
        f"bias: {summary['mean_plate_count_bias']:+.4f}",
        flush=True,
    )
    mean_time = summary["mean_elapsed_seconds"]
    p95_time = summary["p95_elapsed_seconds"]
    throughput = summary["throughput_images_per_minute"]
    print(
        f"Mean/P95 wall time: {mean_time if mean_time is not None else 'N/A'}/"
        f"{p95_time if p95_time is not None else 'N/A'} s | "
        f"throughput: {throughput if throughput is not None else 'N/A'} "
        "images/min",
        flush=True,
    )
    print(
        "OCR text metrics: N/A (object detection only). "
        "Localization mAP: N/A (no ground-truth boxes).",
        flush=True,
    )
    print("-" * 76, flush=True)


def record_model_failure(
    images: list[Path],
    model_metadata: dict[str, Any],
    message: str,
) -> list[dict[str, Any]]:
    return [
        {
            "filename": image.name,
            "model": model_metadata["name"],
            "model_slug": model_metadata["slug"],
            "detections": [],
            "detected_plate_count": 0,
            "raw_detection_count": 0,
            "raw_class_counts": {},
            "elapsed_seconds": None,
            "speed_ms": {},
            "annotated_image": None,
            "error": message,
        }
        for image in images
    ]


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    images_dir = Path(cfg["data"]["images_dir"])
    max_images = (
        args.max_images
        if args.max_images is not None
        else cfg["data"].get("max_images")
    )
    random_seed = int(cfg["data"].get("random_seed", 42))
    available_images, configured_ground_truth = (
        dataset_images_and_ground_truth(
            images_dir,
            delimiter=str(
                cfg["data"].get("filename_delimiter", "_")
            ),
            ground_truth_manifest=cfg["data"].get(
                "ground_truth_manifest"
            ),
        )
    )
    images, selection_description = select_images(
        available_images, max_images, random_seed
    )
    if not images:
        print(f"No images found in {images_dir}.", file=sys.stderr)
        return 1

    models = load_selected_models(cfg["models_csv"])
    if args.models:
        requested = set(args.models)
        models = [model for model in models if model["name"] in requested]
        missing = requested - {model["name"] for model in models}
        if missing:
            print(
                f"Unknown --model selection(s): {sorted(missing)}",
                file=sys.stderr,
            )
            return 2

    base_results_dir = Path(cfg["output"]["results_dir"])
    if selection_description == "all images":
        results_dir = base_results_dir
    else:
        results_dir = (
            base_results_dir
            / "samples"
            / f"n{len(images)}_seed{random_seed}"
        )
    results_dir.mkdir(parents=True, exist_ok=True)
    models_csv_path = Path(cfg["models_csv"])
    shutil.copy2(models_csv_path, results_dir / "model_selection.csv")
    ground_truth = {
        image.name: configured_ground_truth[image.name] for image in images
    }
    save_annotated = (
        bool(cfg["output"].get("save_annotated_images", True))
        and not args.skip_annotated_images
    )

    # Importing Ultralytics initializes PyTorch and is intentionally delayed
    # until configuration and dataset validation have succeeded.
    ultralytics_config_dir = results_dir / ".ultralytics"
    ultralytics_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(
        "YOLO_CONFIG_DIR", str(ultralytics_config_dir.resolve())
    )
    os.environ.setdefault(
        "YOLOV5_CONFIG_DIR", str(ultralytics_config_dir.resolve())
    )
    matplotlib_config_dir = results_dir / ".matplotlib"
    matplotlib_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(
        "MPLCONFIGDIR", str(matplotlib_config_dir.resolve())
    )
    import torch
    import ultralytics
    from ultralytics import YOLO

    configured_device = cfg["inference"].get("device", "auto")
    if str(configured_device).lower() == "auto":
        device: str | int = 0 if torch.cuda.is_available() else "cpu"
    elif str(configured_device).lower() == "cpu":
        device = "cpu"
    else:
        device = int(configured_device)
    half_precision = bool(cfg["inference"].get("half_precision", True)) and (
        device != "cpu"
    )

    print(
        f"YOLO inference only: {len(models)} models x {len(images)} images "
        f"({selection_description}).",
        flush=True,
    )
    print(
        f"Device: {device} | CUDA: {torch.cuda.is_available()} | "
        f"half precision: {half_precision}",
        flush=True,
    )
    print(f"Results directory: {results_dir.resolve()}", flush=True)

    manifest: dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "inference_only",
        "training_or_finetuning_performed": False,
        "config_path": str(Path(args.config).resolve()),
        "dataset_dir": str(images_dir.resolve()),
        "dataset_image_count": len(images),
        "dataset_ground_truth_plate_count": sum(
            count_plates(ground_truth[image.name]) for image in images
        ),
        "selection": selection_description,
        "selected_filenames": [image.name for image in images],
        "inference": cfg["inference"],
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
            "device_argument": device,
            "half_precision": half_precision,
        },
        "models_csv": str(models_csv_path.resolve()),
        "models": [],
    }
    save_json(manifest, results_dir / "run_manifest.json")

    summaries: list[dict[str, Any]] = []
    weights_cache_dir_value = cfg["output"].get("weights_cache_dir")
    weights_cache_dir = (
        Path(weights_cache_dir_value)
        if weights_cache_dir_value
        else results_dir
    )
    for model_index, model_metadata in enumerate(models, start=1):
        model_dir = results_dir / model_metadata["slug"]
        weights_path = (
            weights_cache_dir
            / model_metadata["slug"]
            / "weights"
            / model_metadata["filename"]
        )
        raw_results_path = model_dir / "raw_results.json"
        annotated_dir = model_dir / "annotated_images"
        model_dir.mkdir(parents=True, exist_ok=True)

        print()
        print("=" * 76, flush=True)
        print(
            f"[{model_index}/{len(models)}] {model_metadata['name']}",
            flush=True,
        )
        print("=" * 76, flush=True)
        print(f"Downloading/checking {model_metadata['filename']} ...", flush=True)

        class_names: dict[int, str] = {}
        plate_class_ids: list[int] = []
        plate_class_note = ""
        weights_sha256: str | None = None
        backend = (
            "legacy_yolov5"
            if "YOLOv5" in model_metadata["framework"]
            else "ultralytics"
        )
        try:
            download_file(model_metadata["download_url"], weights_path)
            weights_sha256 = sha256_file(weights_path)
            print(
                f"Weights: {weights_path} "
                f"({weights_path.stat().st_size / 1_000_000:.1f} MB)",
                flush=True,
            )
            if backend == "legacy_yolov5":
                # These two trusted checkpoints contain complete legacy model
                # objects. PyTorch 2.6+ defaults to weights-only loading, so
                # the compatibility runtime must opt into the historical
                # loader. The files come from the exact official/HF URLs in
                # the user-selected CSV registry and their hashes are logged.
                os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
                import yolov5
                import yolov5.models
                import yolov5.models.common
                import yolov5.models.yolo

                # Official v7 checkpoints pickle modules as ``models.*``;
                # the PyPI compatibility package namespaces them under
                # ``yolov5.models.*``.
                sys.modules.setdefault("models", yolov5.models)
                sys.modules.setdefault(
                    "models.common", yolov5.models.common
                )
                sys.modules.setdefault("models.yolo", yolov5.models.yolo)
                yolo_model = yolov5.load(
                    str(weights_path),
                    device=device,
                    verbose=False,
                )
                yolo_model.conf = float(
                    cfg["inference"]["confidence_threshold"]
                )
                yolo_model.iou = float(cfg["inference"]["iou_threshold"])
                yolo_model.max_det = int(
                    cfg["inference"]["max_detections"]
                )
                yolo_model.agnostic = False
                yolo_model.multi_label = False
                if half_precision:
                    yolo_model.half()
            else:
                yolo_model = YOLO(str(weights_path))
            class_names = names_as_dict(yolo_model.names)
            plate_class_ids = choose_plate_class_ids(
                class_names,
                plate_specific=bool(model_metadata["plate_specific"]),
            )
            if plate_class_ids:
                plate_class_note = "Plate class(es): " + ", ".join(
                    f"{index}={class_names[index]}"
                    for index in plate_class_ids
                )
            else:
                plate_class_note = (
                    "No license-plate class in the COCO label set; "
                    "non-plate object boxes are excluded"
                )
            print(f"Classes: {class_names}", flush=True)
            print(plate_class_note, flush=True)
        except Exception as exc:  # noqa: BLE001 - report and continue models
            failure = f"Model setup failed: {type(exc).__name__}: {exc}"
            print(f"ERROR: {failure}", flush=True)
            model_results = record_model_failure(
                images, model_metadata, failure
            )
            model_metadata.update(
                {
                    "class_names": class_names,
                    "plate_class_ids": plate_class_ids,
                    "plate_class_note": failure,
                    "weights_path": str(weights_path),
                    "weights_sha256": weights_sha256,
                    "inference_backend": backend,
                }
            )
            save_json(model_results, raw_results_path)
            summary = evaluate_yolo(
                model_results,
                ground_truth,
                model_metadata=model_metadata,
            )
            summary.update(
                {
                    "class_names": class_names,
                    "plate_class_ids": plate_class_ids,
                    "plate_class_names": [],
                    "weights_path": str(weights_path),
                    "weights_sha256": weights_sha256,
                    "confidence_threshold": cfg["inference"][
                        "confidence_threshold"
                    ],
                    "iou_threshold": cfg["inference"]["iou_threshold"],
                    "image_size": cfg["inference"]["image_size"],
                    "device": device,
                    "half_precision": half_precision,
                    "inference_backend": backend,
                }
            )
            save_model_report(
                model_dir,
                model_results,
                summary,
                ground_truth,
                model_metadata,
                per_image_table_rows=int(
                    cfg["output"].get("per_image_table_rows", 40)
                ),
            )
            summaries.append(summary)
            save_comparison_reports(results_dir, summaries)
            print_summary(summary)
            continue

        model_metadata.update(
            {
                "class_names": class_names,
                "plate_class_ids": plate_class_ids,
                "plate_class_note": plate_class_note,
                "weights_path": str(weights_path),
                "weights_sha256": weights_sha256,
                "inference_backend": backend,
            }
        )
        manifest["models"].append(
            {
                key: model_metadata.get(key)
                for key in [
                    "name",
                    "slug",
                    "Model link",
                    "download_url",
                    "weights_path",
                    "weights_sha256",
                    "framework",
                    "plate_specific",
                    "class_names",
                    "plate_class_ids",
                    "plate_class_note",
                    "inference_backend",
                ]
            }
        )
        save_json(manifest, results_dir / "run_manifest.json")

        completed_by_filename: dict[str, dict[str, Any]] = {}
        if not args.no_resume and raw_results_path.is_file():
            try:
                saved_results = json.loads(
                    raw_results_path.read_text(encoding="utf-8")
                )
                completed_by_filename = {
                    result["filename"]: result
                    for result in saved_results
                    if result.get("weights_sha256") == weights_sha256
                    and result.get("inference_config") == cfg["inference"]
                }
            except (json.JSONDecodeError, OSError, KeyError):
                completed_by_filename = {}

        if (
            cfg["inference"].get("warmup", True)
            and len(completed_by_filename) < len(images)
        ):
            print("Warming up model (not included in timing) ...", flush=True)
            warmup_result = infer_one(
                yolo_model,
                torch,
                images[0],
                model_metadata=model_metadata,
                plate_class_ids=set(plate_class_ids),
                class_names=class_names,
                inference_cfg=cfg["inference"],
                device=device,
                half_precision=half_precision,
                backend=backend,
            )
            if warmup_result["error"]:
                print(
                    f"Warmup warning: {warmup_result['error']}",
                    flush=True,
                )

        model_results: list[dict[str, Any]] = []
        for image_index, image_path in enumerate(images, start=1):
            saved = completed_by_filename.get(image_path.name)
            annotated_path = annotated_dir / output_image_name(image_path)
            can_resume = saved is not None and (
                not save_annotated or annotated_path.is_file()
            )
            if can_resume:
                # A CSV display name can change while the checkpoint and its
                # completed predictions remain identical. Refresh only the
                # presentation metadata when reusing those predictions.
                result = dict(saved)
                result["model"] = model_metadata["name"]
                result["model_slug"] = model_metadata["slug"]
                state = "resumed"
            else:
                result = infer_one(
                    yolo_model,
                    torch,
                    image_path,
                    model_metadata=model_metadata,
                    plate_class_ids=set(plate_class_ids),
                    class_names=class_names,
                    inference_cfg=cfg["inference"],
                    device=device,
                    half_precision=half_precision,
                    backend=backend,
                )
                result["weights_sha256"] = weights_sha256
                result["inference_config"] = cfg["inference"]
                state = "inferred"

                if save_annotated:
                    expected_count = count_plates(
                        ground_truth[image_path.name]
                    )
                    annotation_note = plate_class_note
                    if not plate_class_ids:
                        annotation_note += (
                            f"; raw non-plate objects: "
                            f"{result['raw_detection_count']}"
                        )
                    if result.get("error"):
                        annotation_note = result["error"]
                    annotate_image(
                        image_path,
                        result["detections"],
                        annotated_path,
                        model_name=model_metadata["name"],
                        expected_count=expected_count,
                        elapsed_seconds=result["elapsed_seconds"],
                        class_note=annotation_note,
                        jpeg_quality=int(
                            cfg["output"].get(
                                "annotated_jpeg_quality", 90
                            )
                        ),
                    )
                    result["annotated_image"] = str(
                        annotated_path.relative_to(model_dir)
                    )

            model_results.append(result)
            save_json(model_results, raw_results_path)
            expected_count = count_plates(ground_truth[image_path.name])
            detected_count = (
                0 if result.get("error") else result["detected_plate_count"]
            )
            print(
                f"  [{image_index:03d}/{len(images)}] {image_path.name}: "
                f"{detected_count}/{expected_count} plates, "
                f"{result['elapsed_seconds'] if result['elapsed_seconds'] is not None else 'N/A'} s "
                f"({state})"
                + (f" ERROR: {result['error']}" if result.get("error") else ""),
                flush=True,
            )

        summary = evaluate_yolo(
            model_results,
            ground_truth,
            model_metadata=model_metadata,
        )
        summary.update(
            {
                "class_names": class_names,
                "plate_class_ids": plate_class_ids,
                "plate_class_names": [
                    class_names[index] for index in plate_class_ids
                ],
                "weights_path": str(weights_path),
                "weights_sha256": weights_sha256,
                "source_page": model_metadata.get("Model link"),
                "download_url": model_metadata["download_url"],
                "confidence_threshold": cfg["inference"][
                    "confidence_threshold"
                ],
                "iou_threshold": cfg["inference"]["iou_threshold"],
                "image_size": cfg["inference"]["image_size"],
                "device": device,
                "half_precision": half_precision,
                "inference_backend": backend,
            }
        )
        save_model_report(
            model_dir,
            model_results,
            summary,
            ground_truth,
            model_metadata,
            per_image_table_rows=int(
                cfg["output"].get("per_image_table_rows", 40)
            ),
        )
        summaries.append(summary)
        save_comparison_reports(results_dir, summaries)
        print_summary(summary)

        del yolo_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["completed_model_count"] = len(summaries)
    save_json(manifest, results_dir / "run_manifest.json")
    save_comparison_reports(results_dir, summaries)

    print()
    print("=" * 76, flush=True)
    print(
        f"COMPLETE: {len(summaries)} model reports saved under "
        f"{results_dir.resolve()}",
        flush=True,
    )
    print(
        f"Open {results_dir / 'model_comparison.png'} or "
        f"{results_dir / 'model_comparison.xlsx'} for the comparison.",
        flush=True,
    )
    print("=" * 76, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
