#!/usr/bin/env python3
"""
run_comparison.py
=================
Aggregation and comparison script.

Reads `results/raw_results.json` (produced by run_detection.py) and the
ground-truth file, computes per-model metrics, and prints a comparison table.
An evaluation summary is also written to `results/evaluation_summary.json`.

Usage::

    python run_comparison.py [--config config.yaml]
                             [--results results/raw_results.json]
                             [--ground-truth data/ground_truth.json]
                             [--output results/evaluation_summary.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.evaluator import evaluate
from src.utils import load_ground_truth, load_results, normalize_plate, save_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare VLM plate detection results.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--results", default=None, help="Path to raw_results.json")
    parser.add_argument("--ground-truth", default=None, help="Path to ground_truth.json")
    parser.add_argument("--output", default=None, help="Path for evaluation_summary.json")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def print_table(summary: dict) -> None:
    """Print a formatted comparison table to stdout."""
    col_w = 24
    headers = ["Model", "Exact Match", "Mean CER", "Avg Time (s)", "Images", "Errors"]
    widths = [col_w, 12, 10, 13, 7, 7]

    header_line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    sep = "-" * len(header_line)
    print()
    print("=" * len(header_line))
    print("VLM PLATE DETECTION — MODEL COMPARISON")
    print("=" * len(header_line))
    print(header_line)
    print(sep)

    sorted_models = sorted(summary.items(), key=lambda kv: -kv[1]["exact_match"])
    for model, stats in sorted_models:
        row = [
            model,
            f"{stats['exact_match']:.2%}",
            f"{stats['mean_cer']:.4f}",
            f"{stats['mean_elapsed_seconds']:.2f}",
            str(stats["n_images"]),
            str(stats["n_errors"]),
        ]
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))

    print(sep)
    print()


def print_per_image_breakdown(results: list[dict], ground_truth: dict[str, str]) -> None:
    """Print per-image predictions for each model side by side."""
    filenames = sorted({r["filename"] for r in results})
    models = sorted({r["model"] for r in results})

    # Index by (filename, model)
    index: dict[tuple[str, str], dict] = {
        (r["filename"], r["model"]): r for r in results
    }

    col_w = 20
    print("PER-IMAGE BREAKDOWN")
    print("-" * (col_w + (col_w + 2) * (len(models) + 1)))
    header = "Filename".ljust(col_w) + "  " + "Ground Truth".ljust(col_w) + "  " + "  ".join(m.ljust(col_w) for m in models)
    print(header)
    print("-" * len(header))

    for filename in filenames:
        gt = ground_truth.get(filename, "N/A")
        row = filename.ljust(col_w) + "  " + gt.ljust(col_w) + "  "
        preds = []
        for model in models:
            rec = index.get((filename, model))
            if rec is None:
                preds.append("—".ljust(col_w))
            elif rec.get("error"):
                preds.append("ERROR".ljust(col_w))
            else:
                predicted = rec.get("predicted") or "—"
                match = "✓" if normalize_plate(gt) == normalize_plate(predicted) else "✗"
                preds.append(f"{predicted} {match}".ljust(col_w))
        print(row + "  ".join(preds))

    print()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    results_path = Path(args.results or f"{cfg['output']['results_dir']}/raw_results.json")
    gt_path = Path(args.ground_truth or cfg["data"]["ground_truth"])
    output_path = Path(args.output or f"{cfg['output']['results_dir']}/evaluation_summary.json")

    results = load_results(results_path)
    ground_truth = load_ground_truth(gt_path)

    summary = evaluate(results, ground_truth)

    print_table(summary)
    print_per_image_breakdown(results, ground_truth)

    save_results(summary, output_path)
    print(f"Evaluation summary saved to '{output_path}'.")


if __name__ == "__main__":
    main()
