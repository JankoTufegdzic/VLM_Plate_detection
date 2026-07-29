"""Detection-only metrics for the YOLO plate-model comparison."""

from __future__ import annotations

import math
from statistics import median, stdev
from typing import Any

from src.utils import count_plates, parse_plate_sequence


def _sample_sd(values: list[float]) -> float | None:
    return stdev(values) if len(values) >= 2 else None


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[rank - 1]


def _rounded(value: float | None, digits: int = 4) -> float | None:
    return round(value, digits) if value is not None else None


def evaluate_yolo(
    results: list[dict[str, Any]],
    ground_truth: dict[str, str],
    *,
    model_metadata: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate plate counts, timing, and confidence for one YOLO detector.

    Filename labels provide image-level plate counts and readable registration
    strings, but no ground-truth boxes. YOLO detectors return boxes/classes,
    not registration text. Consequently OCR metrics and localization
    precision/recall/mAP are explicitly reported as ``None``.
    """
    count_errors: list[float] = []
    count_biases: list[float] = []
    detected_counts: list[float] = []
    elapsed_values: list[float] = []
    confidence_values: list[float] = []
    raw_detection_count = 0
    expected_total = 0
    detected_total = 0
    readable_plate_count = 0
    n_text_images = 0
    count_match_count = 0
    n_errors = 0
    excess_detection_count = 0
    missed_detection_count_estimate = 0

    for result in results:
        reference = ground_truth[result["filename"]]
        readable, expected_count = parse_plate_sequence(reference)
        has_error = bool(result.get("error"))
        detected_count = (
            0 if has_error else int(result.get("detected_plate_count", 0))
        )
        bias = detected_count - expected_count

        expected_total += expected_count
        detected_total += detected_count
        readable_plate_count += len(readable)
        n_text_images += int(bool(readable))
        count_errors.append(abs(bias))
        count_biases.append(float(bias))
        detected_counts.append(float(detected_count))
        excess_detection_count += max(0, bias)
        missed_detection_count_estimate += max(0, -bias)
        raw_detection_count += int(result.get("raw_detection_count") or 0)
        if has_error:
            n_errors += 1
        elif detected_count == expected_count:
            count_match_count += 1

        elapsed = result.get("elapsed_seconds")
        if elapsed is not None:
            elapsed_values.append(float(elapsed))
        for detection in result.get("detections") or []:
            confidence_values.append(float(detection["confidence"]))

    n_images = len(results)
    total_elapsed = sum(elapsed_values)
    mean_count_error = sum(count_errors) / n_images if n_images else 0.0
    mean_count_bias = sum(count_biases) / n_images if n_images else 0.0
    mean_detected = sum(detected_counts) / n_images if n_images else 0.0
    mean_elapsed = (
        total_elapsed / len(elapsed_values) if elapsed_values else None
    )
    mean_confidence = (
        sum(confidence_values) / len(confidence_values)
        if confidence_values
        else None
    )

    # Keys shared with the VLM evaluation are retained for side-by-side use.
    # Text-only values are intentionally N/A rather than being scored as zero.
    summary: dict[str, Any] = {
        "model": model_metadata["name"],
        "model_slug": model_metadata["slug"],
        "framework": model_metadata["framework"],
        "plate_specific": model_metadata["plate_specific"],
        "task": "license_plate_object_detection",
        "good_output_definition": (
            "exact expected plate count; OCR text is not produced by YOLO"
        ),
        "good_output_rate": _rounded(
            count_match_count / n_images if n_images else 0.0
        ),
        "good_output_count": count_match_count,
        "not_good_output_count": n_images - count_match_count,
        "exact_match": None,
        "mean_cer": None,
        "std_cer": None,
        "mean_readable_plate_success": None,
        "std_readable_plate_success": None,
        "readable_plate_recall": None,
        "readable_plate_count": readable_plate_count,
        "matched_readable_plate_count": None,
        "text_metrics_status": (
            "N/A: YOLO object detectors localize plates but do not read "
            "registration text"
        ),
        "plate_count_accuracy": _rounded(
            count_match_count / n_images if n_images else 0.0
        ),
        "mean_plate_count_error": _rounded(mean_count_error),
        "std_plate_count_error": _rounded(_sample_sd(count_errors)),
        "ground_truth_plate_count": expected_total,
        "detected_plate_count": detected_total,
        "plate_count_difference": detected_total - expected_total,
        "mean_plate_count_bias": _rounded(mean_count_bias),
        "std_plate_count_bias": _rounded(_sample_sd(count_biases)),
        "mean_detected_plates_per_image": _rounded(mean_detected),
        "std_detected_plates_per_image": _rounded(
            _sample_sd(detected_counts)
        ),
        "excess_detection_count": excess_detection_count,
        "missed_detection_count_estimate": missed_detection_count_estimate,
        "n_images": n_images,
        "n_text_images": n_text_images,
        "n_errors": n_errors,
        "error_rate": _rounded(n_errors / n_images if n_images else 0.0),
        "total_elapsed_seconds": round(total_elapsed, 3),
        "mean_elapsed_seconds": _rounded(mean_elapsed, 3),
        "std_elapsed_seconds": _rounded(_sample_sd(elapsed_values), 3),
        "median_elapsed_seconds": _rounded(
            median(elapsed_values) if elapsed_values else None, 3
        ),
        "p95_elapsed_seconds": _rounded(
            _percentile(elapsed_values, 0.95), 3
        ),
        "throughput_images_per_minute": _rounded(
            (
                len(elapsed_values) * 60 / total_elapsed
                if total_elapsed
                else None
            ),
            3,
        ),
        "raw_all_class_detection_count": raw_detection_count,
        "mean_detection_confidence": _rounded(mean_confidence),
        "std_detection_confidence": _rounded(
            _sample_sd(confidence_values)
        ),
        "median_detection_confidence": _rounded(
            median(confidence_values) if confidence_values else None
        ),
        "p95_detection_confidence": _rounded(
            _percentile(confidence_values, 0.95)
        ),
        "localization_precision": None,
        "localization_recall": None,
        "map50": None,
        "map50_95": None,
        "localization_metrics_status": (
            "N/A: dataset_for_yolo contains image-level counts but no "
            "ground-truth bounding boxes"
        ),
    }
    return summary

