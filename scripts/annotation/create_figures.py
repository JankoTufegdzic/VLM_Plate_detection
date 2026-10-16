#!/usr/bin/env python3
"""Create uncluttered paper figures for the UC3M annotation-budget study."""

from __future__ import annotations

import csv
import os
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(REPOSITORY_ROOT / "results/annotation/.matplotlib"))

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save_figure(figure: plt.Figure, stem: str) -> None:
    output_dir = REPOSITORY_ROOT / "results/annotation/figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    figure.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    aggregate = REPOSITORY_ROOT / "uc3m_yolo_finetuning" / "results" / "aggregate"
    curve = load_csv(aggregate / "yolo_learning_curve.csv")
    vlms = load_csv(aggregate / "vlm_fixed_baselines.csv")
    qwen_one = next(
        row for row in vlms
        if "qwen3-vl:8b-instruct [one stage]" in row["model"]
    )
    qwen_two = next(
        row for row in vlms
        if "qwen3-vl:8b-instruct [two stage" in row["model"]
    )
    x = [int(row["training_images"]) for row in curve]
    positions = list(range(len(x)))

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "lines.linewidth": 2.0,
            "lines.markersize": 5.5,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(7.4, 3.15), constrained_layout=True)
    count = [float(row["plate_count_accuracy"]) for row in curve]
    axes[0].plot(positions, count, color="black", marker="o", label="YOLO11x + FastPlateOCR")
    axes[0].axhline(
        float(qwen_one["plate_count_accuracy"]),
        color="#1f77b4",
        linestyle="--",
        label="Qwen3-VL one-stage (zero-shot)",
    )
    axes[0].set_title("Plate-count accuracy")
    axes[0].set_ylim(0.80, 0.98)

    known = [float(row["known_character_recall"]) for row in curve]
    axes[1].plot(positions, known, color="black", marker="o", label="YOLO11x + FastPlateOCR")
    qwen_low = min(
        float(qwen_one["known_character_recall"]),
        float(qwen_two["known_character_recall"]),
    )
    qwen_high = max(
        float(qwen_one["known_character_recall"]),
        float(qwen_two["known_character_recall"]),
    )
    axes[1].axhspan(
        qwen_low,
        qwen_high,
        color="#1f77b4",
        alpha=0.25,
    )
    axes[1].axhline(
        (qwen_low + qwen_high) / 2,
        color="#1f77b4",
        linestyle="--",
        label="Qwen3-VL one-/two-stage range (zero-shot)",
    )
    axes[1].set_title("Known-character recall")
    axes[1].set_ylim(0.86, 0.985)

    for axis in axes:
        axis.set_xlabel("Labeled UC3M training images")
        axis.set_xticks(positions)
        axis.set_xticklabels([str(value) for value in x], rotation=30, ha="right")
        axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axis.grid(alpha=0.25)
        axis.legend(loc="lower right", frameon=True)
    axes[0].set_ylabel("Test-set performance")
    save_figure(figure, "uc3m_end_to_end_learning_curves")

    figure, axis = plt.subplots(figsize=(7.4, 3.5), constrained_layout=True)
    localization = [
        ("localization_precision_iou50", "Precision@0.50", "#1f77b4"),
        ("localization_recall_iou50", "Recall@0.50", "#ff7f0e"),
        ("localization_f1_iou50", "F1@0.50", "#2ca02c"),
        ("localization_ap50", "AP50", "#d62728"),
    ]
    for field, label, color in localization:
        axis.plot(
            positions,
            [float(row[field]) for row in curve],
            marker="o",
            color=color,
            label=label,
        )
    axis.set_xlabel("Labeled UC3M training images")
    axis.set_ylabel("Test-set localization performance")
    axis.set_xticks(positions)
    axis.set_xticklabels([str(value) for value in x], rotation=25, ha="right")
    axis.set_ylim(0.82, 1.0)
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axis.grid(alpha=0.25)
    axis.legend(ncol=4, loc="lower right")
    save_figure(figure, "uc3m_localization_learning_curves")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
