"""Run recognition-only OCR models on the completed best-YOLO detections."""

from __future__ import annotations

# Support direct execution from the repository root: python scripts/<name>.py
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any

import yaml
from PIL import Image

from src.evaluator import evaluate
from src.ocr_models import OCR_BACKENDS, build_backend
from src.ocr_report import (
    annotate_image,
    render_crop_contact_sheets,
    save_comparison_reports,
    save_cross_pipeline_comparison,
    save_model_report,
)
from src.utils import (
    dataset_images_and_ground_truth,
    parse_structured_model_output,
)


BACKEND_NAMES = {
    "FastPlateOCR": "fastplateocr_cct_s_v2_global",
    "PaddleOCR": "paddleocr_en_ppocrv5_mobile_rec",
    "EasyOCR": "easyocr_english",
    "Tesseract": "tesseract5_lstm_eng_best",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply OCR recognition models to the saved YOLO11x plate boxes "
            "and evaluate with the same metrics as the VLM pipeline."
        )
    )
    parser.add_argument(
        "--config",
        default='configs/yolo_ocr_config.yaml',
        help="YAML configuration file (default: yolo_ocr_config.yaml).",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        help=(
            "Optional OCR backend IDs. Default: every model in "
            "license_plate_ocr_models.csv."
        ),
    )
    parser.add_argument(
        "--max-images",
        type=int,
        help="Optional deterministic prefix for a smoke test.",
    )
    parser.add_argument(
        "--skip-annotated-images",
        action="store_true",
        help="Skip the 410 full-image visualizations.",
    )
    parser.add_argument(
        "--skip-contact-sheets",
        action="store_true",
        help="Skip pages showing every crop and OCR output.",
    )
    return parser.parse_args()


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(value: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def backends_from_csv(path: str | Path) -> list[str]:
    selected: list[str] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            model_name = (row.get("Model") or "").strip()
            matching = [
                backend_id
                for prefix, backend_id in BACKEND_NAMES.items()
                if model_name.lower().startswith(prefix.lower())
            ]
            if not matching:
                raise ValueError(
                    f"Unsupported OCR model in CSV: {model_name!r}"
                )
            if matching[0] not in selected:
                selected.append(matching[0])
    if not selected:
        raise ValueError(f"No OCR models found in {path}")
    return selected


def safe_image_id(filename: str) -> str:
    path = Path(filename)
    safe_stem = "".join(
        character if character.isalnum() or character in "-_" else "-"
        for character in path.stem
    )
    extension = path.suffix.lower().lstrip(".") or "image"
    digest = hashlib.sha1(filename.encode("utf-8")).hexdigest()[:8]
    return f"{safe_stem}__{extension}__{digest}"


def create_crops(
    yolo_results: list[dict[str, Any]],
    images_dir: Path,
    results_dir: Path,
    crop_config: dict[str, Any],
) -> list[dict[str, Any]]:
    crops_dir = results_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    horizontal_ratio = float(
        crop_config.get("horizontal_padding_ratio", 0.08)
    )
    vertical_ratio = float(
        crop_config.get("vertical_padding_ratio", 0.15)
    )
    jpeg_quality = int(crop_config.get("jpeg_quality", 95))
    manifest: list[dict[str, Any]] = []

    for image_result in yolo_results:
        image_path = images_dir / image_result["filename"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        image_width, image_height = image.size
        image_id = safe_image_id(image_result["filename"])
        image_crops: list[dict[str, Any]] = []
        for detection_index, detection in enumerate(
            image_result.get("detections") or [], start=1
        ):
            x1, y1, x2, y2 = [float(value) for value in detection["xyxy"]]
            box_width = max(1.0, x2 - x1)
            box_height = max(1.0, y2 - y1)
            padded = [
                max(0, int(x1 - box_width * horizontal_ratio)),
                max(0, int(y1 - box_height * vertical_ratio)),
                min(
                    image_width,
                    int(x2 + box_width * horizontal_ratio + 0.999),
                ),
                min(
                    image_height,
                    int(y2 + box_height * vertical_ratio + 0.999),
                ),
            ]
            if padded[2] <= padded[0]:
                padded[2] = min(image_width, padded[0] + 1)
            if padded[3] <= padded[1]:
                padded[3] = min(image_height, padded[1] + 1)
            crop_name = f"{image_id}__plate_{detection_index:03d}.jpg"
            crop_path = crops_dir / crop_name
            if not crop_path.is_file():
                image.crop(tuple(padded)).save(
                    crop_path,
                    "JPEG",
                    quality=jpeg_quality,
                    optimize=True,
                )
            item = {
                "filename": image_result["filename"],
                "detection_index": detection_index,
                "crop_path": str(crop_path.relative_to(results_dir)),
                "detection_xyxy": detection["xyxy"],
                "padded_xyxy": padded,
                "detection_confidence": detection["confidence"],
                "crop_width": padded[2] - padded[0],
                "crop_height": padded[3] - padded[1],
            }
            manifest.append(item)
            image_crops.append(item)
        image_result["_crops"] = image_crops
    save_json(manifest, results_dir / "crop_manifest.json")
    return manifest


def run_backend(
    backend_id: str,
    yolo_results: list[dict[str, Any]],
    results_dir: Path,
    model_assets_dir: Path,
    ocr_config: dict[str, Any],
    detector_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print(f"\nInitializing {backend_id} ...", flush=True)
    init_started = time.perf_counter()
    backend = build_backend(backend_id, model_assets_dir, ocr_config)
    init_seconds = time.perf_counter() - init_started
    metadata = backend.metadata()
    model_name = f"{detector_name} + {metadata['display_name']}"
    confidence_floor = float(ocr_config.get("minimum_confidence", 0.0))
    results: list[dict[str, Any]] = []

    for image_index, yolo_result in enumerate(yolo_results, start=1):
        crop_items = yolo_result.get("_crops") or []
        crop_paths = [
            results_dir / item["crop_path"] for item in crop_items
        ]
        ocr_started = time.perf_counter()
        predictions = backend.recognize(crop_paths)
        ocr_seconds = time.perf_counter() - ocr_started

        prediction_rows: list[dict[str, Any]] = []
        plates: list[str | None] = []
        for crop_item, prediction in zip(crop_items, predictions):
            prediction_data = prediction.as_dict()
            prediction_data.update(
                {
                    "detection_index": crop_item["detection_index"],
                    "crop_path": crop_item["crop_path"],
                }
            )
            if (
                prediction_data["text"] is not None
                and prediction_data["confidence"] is not None
                and prediction_data["confidence"] < confidence_floor
            ):
                prediction_data["below_confidence_threshold"] = True
                prediction_data["text"] = None
            else:
                prediction_data["below_confidence_threshold"] = False
            plates.append(prediction_data["text"])
            prediction_rows.append(prediction_data)

        raw_output = json.dumps(
            {"plates": plates}, ensure_ascii=False
        )
        _parsed_plates, encoded_prediction = parse_structured_model_output(
            raw_output
        )
        detector_seconds = float(
            yolo_result.get("elapsed_seconds") or 0.0
        )
        result = {
            "model": model_name,
            "model_slug": backend_id,
            "filename": yolo_result["filename"],
            "raw_output": raw_output,
            "plates": plates,
            "predicted": encoded_prediction,
            "elapsed_seconds": round(detector_seconds + ocr_seconds, 6),
            "detector_elapsed_seconds": round(detector_seconds, 6),
            "ocr_elapsed_seconds": round(ocr_seconds, 6),
            "detections": yolo_result.get("detections") or [],
            "ocr_predictions": prediction_rows,
            "annotated_image": None,
            "error": yolo_result.get("error"),
        }
        results.append(result)
        print(
            f"\r  {image_index:>3}/{len(yolo_results)} images",
            end="",
            flush=True,
        )
    print(flush=True)
    return results, {
        **metadata,
        "pipeline_model_name": model_name,
        "initialization_seconds": round(init_seconds, 6),
        "minimum_confidence": confidence_floor,
    }


def enrich_summary(
    summary: dict[str, Any],
    results: list[dict[str, Any]],
    backend_metadata: dict[str, Any],
    detector_name: str,
) -> dict[str, Any]:
    predictions = [
        item
        for result in results
        for item in (result.get("ocr_predictions") or [])
    ]
    confidences = [
        float(item["confidence"])
        for item in predictions
        if item.get("confidence") is not None
    ]
    ocr_total = sum(
        float(result.get("ocr_elapsed_seconds") or 0.0)
        for result in results
    )
    detector_total = sum(
        float(result.get("detector_elapsed_seconds") or 0.0)
        for result in results
    )
    summary.update(
        {
            "detector": detector_name,
            "detector_confidence_threshold": 0.25,
            "detector_iou_threshold": 0.45,
            "ocr_backend_id": backend_metadata["backend_id"],
            "ocr_backend": backend_metadata,
            "ocr_confidence_threshold": backend_metadata[
                "minimum_confidence"
            ],
            "detected_crop_count": len(predictions),
            "ocr_readable_output_count": sum(
                item.get("text") is not None for item in predictions
            ),
            "ocr_unreadable_output_count": sum(
                item.get("text") is None for item in predictions
            ),
            "ocr_failure_count": sum(
                bool(item.get("error")) for item in predictions
            ),
            "mean_ocr_confidence": (
                round(fmean(confidences), 4) if confidences else None
            ),
            "total_detector_seconds": round(detector_total, 3),
            "total_ocr_seconds": round(ocr_total, 3),
            "mean_ocr_seconds_per_detected_crop": (
                round(ocr_total / len(predictions), 6)
                if predictions
                else None
            ),
            "timing_definition": (
                "elapsed_seconds = saved YOLO11x detector inference time + "
                "OCR recognition wall time; model initialization and report "
                "generation are excluded"
            ),
            "count_definition": (
                "Every retained YOLO11x detection is one plate position. "
                "Empty/failed OCR remains an unreadable position."
            ),
        }
    )
    return summary


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    data_config = config["data"]
    output_config = config["output"]
    images_dir = Path(data_config["images_dir"])
    yolo_results_path = Path(data_config["yolo_results_json"])
    results_dir = Path(output_config["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    detector_name = str(
        data_config.get("detector_name")
        or "MorseTechLab YOLO11x License Plate"
    )

    os.environ.setdefault(
        "MPLCONFIGDIR", str((results_dir / ".matplotlib").resolve())
    )
    models_csv = Path(config["models_csv"])
    selected_backends = args.models or backends_from_csv(models_csv)
    unknown = sorted(set(selected_backends) - set(OCR_BACKENDS))
    if unknown:
        raise ValueError(f"Unknown OCR backend IDs: {', '.join(unknown)}")

    all_images, configured_ground_truth = dataset_images_and_ground_truth(
        images_dir,
        delimiter=str(data_config.get("filename_delimiter", "_")),
        ground_truth_manifest=data_config.get("ground_truth_manifest"),
    )
    yolo_results = load_json(yolo_results_path)
    yolo_by_filename = {row["filename"]: row for row in yolo_results}
    missing = [image.name for image in all_images if image.name not in yolo_by_filename]
    if missing:
        raise ValueError(
            f"YOLO11x results are missing {len(missing)} dataset images."
        )
    selected_images = all_images[: args.max_images] if args.max_images else all_images
    yolo_results = [
        dict(yolo_by_filename[image.name]) for image in selected_images
    ]
    ground_truth = {
        image.name: configured_ground_truth[image.name]
        for image in selected_images
    }

    print(
        f"Using {len(selected_images)} images and the frozen YOLO11x boxes "
        f"from {yolo_results_path}.",
        flush=True,
    )
    crop_manifest = create_crops(
        yolo_results,
        images_dir,
        results_dir,
        config["crop"],
    )
    print(f"Prepared {len(crop_manifest)} shared plate crops.", flush=True)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "config": config,
        "models_csv": str(models_csv.resolve()),
        "yolo_results_json": str(yolo_results_path.resolve()),
        "images": len(selected_images),
        "crops": len(crop_manifest),
        "selected_backends": selected_backends,
        "models": [],
    }
    save_json(manifest, results_dir / "run_manifest.json")

    all_results: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    model_assets_dir = Path(
        output_config.get("model_assets_dir")
        or (results_dir / "model_assets")
    )
    for model_index, backend_id in enumerate(selected_backends, start=1):
        print(
            f"\n[{model_index}/{len(selected_backends)}] {backend_id}",
            flush=True,
        )
        model_dir = results_dir / backend_id
        model_dir.mkdir(parents=True, exist_ok=True)
        results, backend_metadata = run_backend(
            backend_id,
            yolo_results,
            results_dir,
            model_assets_dir,
            config["ocr"],
            detector_name,
        )
        model_name = backend_metadata["pipeline_model_name"]
        summary = evaluate(results, ground_truth)[model_name]
        summary["model"] = model_name
        enrich_summary(
            summary,
            results,
            backend_metadata,
            detector_name,
        )

        save_annotated = bool(
            output_config.get("save_annotated_images", True)
        ) and not args.skip_annotated_images
        if save_annotated:
            annotated_dir = model_dir / "annotated_images"
            for result in results:
                output_name = f"{safe_image_id(result['filename'])}.jpg"
                output_path = annotated_dir / output_name
                annotate_image(
                    images_dir / result["filename"],
                    result,
                    ground_truth[result["filename"]],
                    output_path,
                )
                result["annotated_image"] = str(
                    output_path.relative_to(model_dir)
                )

        save_model_report(
            model_dir,
            results,
            summary,
            ground_truth,
            table_rows_per_page=int(
                output_config.get("per_image_table_rows", 40)
            ),
        )
        save_contacts = bool(
            output_config.get("save_crop_contact_sheets", True)
        ) and not args.skip_contact_sheets
        if save_contacts:
            render_crop_contact_sheets(
                results,
                results_dir,
                model_dir / "crop_output_images",
                crops_per_page=int(
                    output_config.get("crops_per_contact_sheet", 30)
                ),
            )

        all_results.extend(results)
        summaries.append(summary)
        manifest["models"].append(backend_metadata)
        save_json(manifest, results_dir / "run_manifest.json")
        exact_text = (
            f"{summary['exact_match']:.4f}"
            if summary["exact_match"] is not None
            else "N/A"
        )
        cer_text = (
            f"{summary['mean_cer']:.4f}"
            if summary["mean_cer"] is not None
            else "N/A"
        )
        recall_text = (
            f"{summary['readable_plate_recall']:.4f}"
            if summary["readable_plate_recall"] is not None
            else "N/A"
        )
        print(
            f"  exact={exact_text}, CER={cer_text}, "
            f"readable recall={recall_text}",
            flush=True,
        )

    save_comparison_reports(
        results_dir,
        all_results,
        summaries,
        ground_truth,
    )
    save_cross_pipeline_comparison(
        results_dir,
        summaries,
        output_config.get(
            "vlm_summary_path", 'results/vlm/baseline/evaluation_summary.json'
        ),
    )
    print(f"\nFinished. Results: {results_dir.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
