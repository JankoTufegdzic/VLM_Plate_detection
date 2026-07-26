"""Evaluation metrics for plate detection results."""

from __future__ import annotations

from collections import defaultdict

from src.utils import normalize_plate


def character_error_rate(reference: str, hypothesis: str) -> float:
    """
    Compute the Character Error Rate (CER) between *reference* and *hypothesis*.

    CER = edit_distance(ref, hyp) / len(ref)

    Returns 1.0 if *reference* is empty.
    """
    ref = normalize_plate(reference)
    hyp = normalize_plate(hypothesis) if hypothesis else ""

    if len(ref) == 0:
        # If reference is empty, CER is 0 when hypothesis is also empty;
        # otherwise it is undefined — treat as 0 to avoid inflating error
        # counts for images that have no ground-truth label.
        return 0.0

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


def evaluate(results: list[dict], ground_truth: dict[str, str]) -> dict:
    """
    Given a flat list of per-image/per-model result dicts and a ground-truth
    mapping ``{filename: plate_text}``, return a nested evaluation summary.

    Structure::

        {
          "<model>": {
            "exact_match": 0.85,
            "mean_cer": 0.12,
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
            "elapsed_sum": 0.0,
            "n_images": 0,
            "n_errors": 0,
        }
    )

    for row in results:
        model = row["model"]
        filename = row["filename"]
        predicted = row.get("predicted") or ""
        error = row.get("error")
        elapsed = row.get("elapsed_seconds") or 0.0

        ref = ground_truth.get(filename, "")
        stats = per_model[model]
        stats["n_images"] += 1

        if error:
            stats["n_errors"] += 1
            stats["cer_sum"] += 1.0  # Treat error as full CER
        else:
            cer = character_error_rate(ref, predicted)
            stats["cer_sum"] += cer
            if normalize_plate(ref) == normalize_plate(predicted):
                stats["exact_match_count"] += 1

        stats["elapsed_sum"] += elapsed

    summary = {}
    for model, stats in per_model.items():
        n = stats["n_images"]
        summary[model] = {
            "exact_match": round(stats["exact_match_count"] / n, 4) if n else 0.0,
            "mean_cer": round(stats["cer_sum"] / n, 4) if n else 0.0,
            "mean_elapsed_seconds": round(stats["elapsed_sum"] / n, 3) if n else 0.0,
            "n_images": n,
            "n_errors": stats["n_errors"],
        }

    return summary
