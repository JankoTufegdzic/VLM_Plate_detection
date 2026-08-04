"""Evaluation metrics for plate detection results."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import median, stdev

from src.utils import (
    count_plates,
    format_approach_name,
    normalize_registration_text,
    parse_plate_sequence,
)


def normalize_registration(text: str | None) -> str:
    """Normalize one registration for character-level comparison."""
    return normalize_registration_text(text)


def character_error_rate(reference: str, hypothesis: str) -> float:
    """
    Compute the Character Error Rate (CER) between *reference* and *hypothesis*.

    CER = edit_distance(ref, hyp) / len(ref)

    Returns 1.0 if *reference* is empty.
    """
    ref = normalize_registration(reference)
    hyp = normalize_registration(hypothesis)

    if len(ref) == 0:
        # If reference is empty, CER is 0 when hypothesis is also empty;
        # otherwise it is undefined — treat as 0 to avoid inflating error
        # counts for images that have no ground-truth label.
        return 0.0 if len(hyp) == 0 else 1.0

    # Standard Levenshtein distance
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(prev[j] + 1, dp[j - 1] + 1, prev[j - 1] + cost)
    return dp[m] / n


def character_edit_operations(
    reference: str,
    hypothesis: str,
) -> list[tuple[str, str | None, str | None, int]]:
    """
    Align one expected and predicted registration with Levenshtein edits.

    Each result is ``(operation, expected_char, predicted_char, position)``.
    Operations are ``match``, ``substitution``, ``deletion``, or ``insertion``.
    Positions are one-based relative to the expected registration.
    """
    ref = normalize_registration(reference)
    hyp = normalize_registration(hypothesis)
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            substitution_cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + substitution_cost,
            )

    reversed_operations: list[
        tuple[str, str | None, str | None, int]
    ] = []
    i, j = n, m
    while i > 0 or j > 0:
        if (
            i > 0
            and j > 0
            and ref[i - 1] == hyp[j - 1]
            and dp[i][j] == dp[i - 1][j - 1]
        ):
            reversed_operations.append(
                ("match", ref[i - 1], hyp[j - 1], i)
            )
            i -= 1
            j -= 1
        elif (
            i > 0
            and j > 0
            and dp[i][j] == dp[i - 1][j - 1] + 1
        ):
            reversed_operations.append(
                ("substitution", ref[i - 1], hyp[j - 1], i)
            )
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            reversed_operations.append(("deletion", ref[i - 1], None, i))
            i -= 1
        else:
            reversed_operations.append(
                ("insertion", None, hyp[j - 1], i + 1)
            )
            j -= 1

    return list(reversed(reversed_operations))


def closest_readable_plate_matches(
    reference: str,
    hypothesis: str,
) -> list[tuple[str, str | None]]:
    """
    Pair every readable expected plate with the closest unique prediction.

    The global assignment minimizes the sum of per-plate CER values. An
    expected plate can remain unmatched at a cost of one full error.
    """
    references, _reference_count = parse_plate_sequence(reference)
    hypotheses, _hypothesis_count = parse_plate_sequence(hypothesis)

    @lru_cache(maxsize=None)
    def minimum_assignment(
        reference_index: int,
        used_hypotheses: int,
    ) -> tuple[float, tuple[int | None, ...]]:
        if reference_index == len(references):
            return 0.0, ()

        remaining_cost, remaining_assignment = minimum_assignment(
            reference_index + 1,
            used_hypotheses,
        )
        best = (1.0 + remaining_cost, (None,) + remaining_assignment)

        for hypothesis_index, predicted_plate in enumerate(hypotheses):
            hypothesis_bit = 1 << hypothesis_index
            if used_hypotheses & hypothesis_bit:
                continue
            remaining_cost, remaining_assignment = minimum_assignment(
                reference_index + 1,
                used_hypotheses | hypothesis_bit,
            )
            candidate = (
                character_error_rate(
                    references[reference_index],
                    predicted_plate,
                )
                + remaining_cost,
                (hypothesis_index,) + remaining_assignment,
            )
            if candidate[0] < best[0]:
                best = candidate

        return best

    _cost, assignment = minimum_assignment(0, 0)
    return [
        (
            expected_plate,
            hypotheses[hypothesis_index]
            if hypothesis_index is not None
            else None,
        )
        for expected_plate, hypothesis_index in zip(references, assignment)
    ]


def readable_text_exact_match(reference: str, hypothesis: str) -> bool | None:
    """
    Check whether every known registration is present in the prediction.

    Registrations predicted for unreadable ground-truth positions are ignored
    here and evaluated separately by the plate-count metrics. ``None`` means
    the image has no readable ground-truth registration to score.
    """
    reference_plates, _reference_count = parse_plate_sequence(reference)
    if not reference_plates:
        return None

    predicted_plates, _predicted_count = parse_plate_sequence(hypothesis)
    return not (Counter(reference_plates) - Counter(predicted_plates))


def readable_plate_match_details(
    reference: str,
    hypothesis: str,
) -> tuple[list[str], list[str]]:
    """
    Return the exactly matched and missing readable ground-truth plates.

    Matching is order-independent and duplicate-aware. For example, if the
    reference contains the same registration twice but it is predicted once,
    one copy is matched and the other is missing.
    """
    reference_plates, _reference_count = parse_plate_sequence(reference)
    predicted_plates, _predicted_count = parse_plate_sequence(hypothesis)
    remaining_predictions = Counter(predicted_plates)
    matched: list[str] = []
    missing: list[str] = []

    for plate in reference_plates:
        if remaining_predictions[plate] > 0:
            matched.append(plate)
            remaining_predictions[plate] -= 1
        else:
            missing.append(plate)

    return matched, missing


def readable_plate_success_rate(
    reference: str,
    hypothesis: str,
) -> float | None:
    """Return the fraction of readable ground-truth plates matched exactly."""
    reference_plates, _reference_count = parse_plate_sequence(reference)
    if not reference_plates:
        return None

    matched, _missing = readable_plate_match_details(reference, hypothesis)
    return len(matched) / len(reference_plates)


def output_is_good(reference: str, hypothesis: str) -> bool:
    """
    Return whether an output is fully good under the verifiable ground truth.

    A good output has the exact expected plate count and contains every
    readable ground-truth registration. Text on ground-truth plates marked
    unreadable cannot be verified, but those plates still affect the count.
    """
    _matched, missing = readable_plate_match_details(reference, hypothesis)
    return (
        not missing
        and count_plates(hypothesis) == count_plates(reference)
    )


def readable_plate_error_rate(
    reference: str,
    hypothesis: str,
) -> float | None:
    """
    Compute minimum CER matching for known ground-truth registrations.

    Extra predicted text is ignored because it may belong to an unreadable
    ground-truth position. ``None`` means there is no readable registration
    whose text can be evaluated.
    """
    references, _reference_count = parse_plate_sequence(reference)
    if not references:
        return None

    hypotheses, _hypothesis_count = parse_plate_sequence(hypothesis)

    @lru_cache(maxsize=None)
    def minimum_error(reference_index: int, used_hypotheses: int) -> float:
        if reference_index == len(references):
            return 0.0

        # The known registration may be completely missed.
        best = 1.0 + minimum_error(reference_index + 1, used_hypotheses)
        for hypothesis_index, predicted_plate in enumerate(hypotheses):
            hypothesis_bit = 1 << hypothesis_index
            if used_hypotheses & hypothesis_bit:
                continue
            error = character_error_rate(
                references[reference_index],
                predicted_plate,
            )
            best = min(
                best,
                error
                + minimum_error(
                    reference_index + 1,
                    used_hypotheses | hypothesis_bit,
                ),
            )
        return best

    return minimum_error(0, 0) / len(references)


def percentile(values: list[float], percentile_value: float) -> float:
    """Return a nearest-rank percentile for a non-empty list."""
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile_value * len(ordered)))
    return ordered[rank - 1]


def sample_standard_deviation(values: list[float]) -> float | None:
    """Return sample SD (n - 1 denominator), or ``None`` for fewer than 2 values."""
    return stdev(values) if len(values) >= 2 else None


def evaluate(results: list[dict], ground_truth: dict[str, str]) -> dict:
    """
    Given a flat list of per-image/per-model result dicts and a ground-truth
    mapping ``{filename: plate_text}``, return a nested evaluation summary.

    Structure::

        {
          "<model>": {
            "exact_match": 0.85,
            "mean_cer": 0.12,
            "plate_count_accuracy": 0.90,
            "mean_plate_count_error": 0.10,
            "ground_truth_plate_count": 25,
            "detected_plate_count": 24,
            "mean_elapsed_seconds": 4.3,
            "n_images": 20,
            "n_errors": 1,
          },
          ...
        }
    """
    per_model: dict[str, dict] = defaultdict(
        lambda: {
            "exact_match_count": 0,
            "cer_sum": 0.0,
            "cer_values": [],
            "readable_success_values": [],
            "elapsed_sum": 0.0,
            "elapsed_values": [],
            "n_images": 0,
            "n_text_images": 0,
            "n_errors": 0,
            "good_output_count": 0,
            "readable_plate_count": 0,
            "matched_readable_plate_count": 0,
            "plate_count_match_count": 0,
            "plate_count_error_sum": 0,
            "plate_count_error_values": [],
            "plate_count_bias_values": [],
            "detected_plate_count_values": [],
            "ground_truth_plate_count": 0,
            "detected_plate_count": 0,
            "n_stage1_attempts": 0,
            "n_stage1_counts": 0,
            "stage1_count_match_count": 0,
            "stage1_count_error_sum": 0,
            "stage1_count_bias_sum": 0,
            "stage1_predicted_plate_count": 0,
            "stage1_overcount_count": 0,
            "stage1_undercount_count": 0,
            "stage1_correct_good_count": 0,
            "stage1_incorrect_good_count": 0,
            "n_count_consistency": 0,
            "count_consistent_count": 0,
            "stage1_elapsed_values": [],
            "stage2_elapsed_values": [],
        }
    )

    for row in results:
        model = format_approach_name(
            row["model"],
            row.get("method"),
        )
        filename = row["filename"]
        predicted = row.get("predicted") or ""
        error = row.get("error")
        elapsed = row.get("elapsed_seconds")

        ref = ground_truth.get(filename, "")
        reference_readable_plates, _ = parse_plate_sequence(ref)
        reference_plate_count = count_plates(ref)
        detected_plate_count = 0 if error else count_plates(predicted)
        matched_plates, _missing_plates = readable_plate_match_details(
            ref,
            "" if error else predicted,
        )
        stats = per_model[model]
        stats["n_images"] += 1
        stats["readable_plate_count"] += len(reference_readable_plates)
        stats["matched_readable_plate_count"] += len(matched_plates)
        stats["ground_truth_plate_count"] += reference_plate_count
        stats["detected_plate_count"] += detected_plate_count
        count_bias = detected_plate_count - reference_plate_count
        count_error = abs(count_bias)
        stats["plate_count_error_sum"] += count_error
        stats["plate_count_error_values"].append(count_error)
        stats["plate_count_bias_values"].append(count_bias)
        stats["detected_plate_count_values"].append(detected_plate_count)
        if not error and detected_plate_count == reference_plate_count:
            stats["plate_count_match_count"] += 1
        is_good = not error and output_is_good(ref, predicted)
        if is_good:
            stats["good_output_count"] += 1

        if row.get("method") == "two_stage_count_conditioned":
            stats["n_stage1_attempts"] += 1

        stage1_count = row.get("stage1_plate_count")
        if stage1_count is not None:
            stats["n_stage1_counts"] += 1
            stats["stage1_predicted_plate_count"] += stage1_count
            stage1_bias = stage1_count - reference_plate_count
            stats["stage1_count_error_sum"] += abs(stage1_bias)
            stats["stage1_count_bias_sum"] += stage1_bias
            if stage1_bias == 0:
                stats["stage1_count_match_count"] += 1
                if is_good:
                    stats["stage1_correct_good_count"] += 1
            else:
                if stage1_bias > 0:
                    stats["stage1_overcount_count"] += 1
                else:
                    stats["stage1_undercount_count"] += 1
                if is_good:
                    stats["stage1_incorrect_good_count"] += 1

        count_consistent = row.get("count_consistent")
        if isinstance(count_consistent, bool):
            stats["n_count_consistency"] += 1
            if count_consistent:
                stats["count_consistent_count"] += 1

        stage1_elapsed = row.get("stage1_elapsed_seconds")
        if stage1_elapsed is not None:
            stats["stage1_elapsed_values"].append(stage1_elapsed)
        stage2_elapsed = row.get("stage2_elapsed_seconds")
        if stage2_elapsed is not None:
            stats["stage2_elapsed_values"].append(stage2_elapsed)

        text_error_rate = readable_plate_error_rate(
            ref,
            "" if error else predicted,
        )
        if text_error_rate is not None:
            stats["n_text_images"] += 1
            stats["cer_sum"] += text_error_rate
            stats["cer_values"].append(text_error_rate)
            stats["readable_success_values"].append(
                len(matched_plates) / len(reference_readable_plates)
            )
            if not error and readable_text_exact_match(ref, predicted):
                stats["exact_match_count"] += 1

        if error:
            stats["n_errors"] += 1

        if elapsed is not None:
            stats["elapsed_sum"] += elapsed
            stats["elapsed_values"].append(elapsed)

    summary = {}
    for model, stats in per_model.items():
        n = stats["n_images"]
        n_text = stats["n_text_images"]
        elapsed_values = stats["elapsed_values"]
        total_elapsed = stats["elapsed_sum"]
        readable_count = stats["readable_plate_count"]
        cer_values = stats["cer_values"]
        readable_success_values = stats["readable_success_values"]
        plate_count_error_values = stats["plate_count_error_values"]
        plate_count_bias_values = stats["plate_count_bias_values"]
        detected_plate_count_values = stats["detected_plate_count_values"]
        count_difference = (
            stats["detected_plate_count"] - stats["ground_truth_plate_count"]
        )
        good_output_count = stats["good_output_count"]
        n_stage1_attempts = stats["n_stage1_attempts"]
        n_stage1 = stats["n_stage1_counts"]
        stage1_correct = stats["stage1_count_match_count"]
        stage1_incorrect = n_stage1 - stage1_correct
        n_consistency = stats["n_count_consistency"]
        stage1_elapsed_values = stats["stage1_elapsed_values"]
        stage2_elapsed_values = stats["stage2_elapsed_values"]
        summary[model] = {
            "good_output_rate": (
                round(good_output_count / n, 4) if n else 0.0
            ),
            "good_output_count": good_output_count,
            "not_good_output_count": n - good_output_count,
            "exact_match": (
                round(stats["exact_match_count"] / n_text, 4)
                if n_text
                else None
            ),
            "mean_cer": (
                round(stats["cer_sum"] / n_text, 4) if n_text else None
            ),
            "std_cer": (
                round(sample_standard_deviation(cer_values), 4)
                if len(cer_values) >= 2
                else None
            ),
            "mean_readable_plate_success": (
                round(
                    sum(readable_success_values)
                    / len(readable_success_values),
                    4,
                )
                if readable_success_values
                else None
            ),
            "std_readable_plate_success": (
                round(
                    sample_standard_deviation(readable_success_values),
                    4,
                )
                if len(readable_success_values) >= 2
                else None
            ),
            "readable_plate_recall": (
                round(
                    stats["matched_readable_plate_count"] / readable_count,
                    4,
                )
                if readable_count
                else None
            ),
            "readable_plate_count": readable_count,
            "matched_readable_plate_count": stats[
                "matched_readable_plate_count"
            ],
            "mean_elapsed_seconds": (
                round(total_elapsed / len(elapsed_values), 3)
                if elapsed_values
                else None
            ),
            "std_elapsed_seconds": (
                round(sample_standard_deviation(elapsed_values), 3)
                if len(elapsed_values) >= 2
                else None
            ),
            "median_elapsed_seconds": (
                round(median(elapsed_values), 3) if elapsed_values else None
            ),
            "p95_elapsed_seconds": (
                round(percentile(elapsed_values, 0.95), 3)
                if elapsed_values
                else None
            ),
            "total_elapsed_seconds": round(total_elapsed, 3),
            "throughput_images_per_minute": (
                round(len(elapsed_values) * 60 / total_elapsed, 3)
                if total_elapsed
                else None
            ),
            "plate_count_accuracy": (
                round(stats["plate_count_match_count"] / n, 4) if n else 0.0
            ),
            "mean_plate_count_error": (
                round(stats["plate_count_error_sum"] / n, 4) if n else 0.0
            ),
            "std_plate_count_error": (
                round(
                    sample_standard_deviation(plate_count_error_values),
                    4,
                )
                if len(plate_count_error_values) >= 2
                else None
            ),
            "ground_truth_plate_count": stats["ground_truth_plate_count"],
            "detected_plate_count": stats["detected_plate_count"],
            "plate_count_difference": count_difference,
            "mean_plate_count_bias": (
                round(count_difference / n, 4) if n else 0.0
            ),
            "std_plate_count_bias": (
                round(
                    sample_standard_deviation(plate_count_bias_values),
                    4,
                )
                if len(plate_count_bias_values) >= 2
                else None
            ),
            "mean_detected_plates_per_image": (
                round(
                    sum(detected_plate_count_values)
                    / len(detected_plate_count_values),
                    4,
                )
                if detected_plate_count_values
                else None
            ),
            "std_detected_plates_per_image": (
                round(
                    sample_standard_deviation(detected_plate_count_values),
                    4,
                )
                if len(detected_plate_count_values) >= 2
                else None
            ),
            "n_images": n,
            "n_text_images": n_text,
            "n_errors": stats["n_errors"],
            "error_rate": round(stats["n_errors"] / n, 4) if n else 0.0,
            "n_stage1_attempts": n_stage1_attempts,
            "n_stage1_counts": n_stage1,
            "stage1_output_success_rate": (
                round(n_stage1 / n_stage1_attempts, 4)
                if n_stage1_attempts
                else None
            ),
            "stage1_count_accuracy": (
                round(stage1_correct / n_stage1_attempts, 4)
                if n_stage1_attempts
                else None
            ),
            "stage1_mean_count_error": (
                round(stats["stage1_count_error_sum"] / n_stage1, 4)
                if n_stage1
                else None
            ),
            "stage1_mean_count_bias": (
                round(stats["stage1_count_bias_sum"] / n_stage1, 4)
                if n_stage1
                else None
            ),
            "stage1_predicted_plate_count": stats[
                "stage1_predicted_plate_count"
            ],
            "stage1_overcount_rate": (
                round(stats["stage1_overcount_count"] / n_stage1, 4)
                if n_stage1
                else None
            ),
            "stage1_undercount_rate": (
                round(stats["stage1_undercount_count"] / n_stage1, 4)
                if n_stage1
                else None
            ),
            "good_rate_given_stage1_correct": (
                round(
                    stats["stage1_correct_good_count"] / stage1_correct,
                    4,
                )
                if stage1_correct
                else None
            ),
            "good_rate_given_stage1_incorrect": (
                round(
                    stats["stage1_incorrect_good_count"] / stage1_incorrect,
                    4,
                )
                if stage1_incorrect
                else None
            ),
            "count_consistency_rate": (
                round(stats["count_consistent_count"] / n_consistency, 4)
                if n_consistency
                else None
            ),
            "mean_stage1_elapsed_seconds": (
                round(
                    sum(stage1_elapsed_values) / len(stage1_elapsed_values),
                    3,
                )
                if stage1_elapsed_values
                else None
            ),
            "mean_stage2_elapsed_seconds": (
                round(
                    sum(stage2_elapsed_values) / len(stage2_elapsed_values),
                    3,
                )
                if stage2_elapsed_values
                else None
            ),
        }

    return summary
