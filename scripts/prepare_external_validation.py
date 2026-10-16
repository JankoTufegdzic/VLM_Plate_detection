#!/usr/bin/env python3
"""Validate native external annotations and create evaluation manifests."""

from __future__ import annotations

# Support direct execution from the repository root: python scripts/<name>.py
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
from pathlib import Path

from src.external_datasets import (
    SUPPORTED_EXTERNAL_DATASETS,
    build_external_manifest,
    save_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare OpenALPR-EU and/or UC3M-LP native annotations for the "
            "common VLM versus YOLO+OCR evaluator."
        )
    )
    parser.add_argument(
        "--dataset",
        action="append",
        choices=[*SUPPORTED_EXTERNAL_DATASETS, "all"],
        help="Dataset to prepare; repeat as needed (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path('results/external/validation/manifests'),
    )
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--uc3m-split",
        choices=["train", "test"],
        default="test",
    )
    return parser.parse_args()


def selected_datasets(values: list[str] | None) -> list[str]:
    if not values or "all" in values:
        return list(SUPPORTED_EXTERNAL_DATASETS)
    return list(dict.fromkeys(values))


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset in selected_datasets(args.dataset):
        manifest = build_external_manifest(
            dataset,
            uc3m_split=args.uc3m_split,
            max_images=args.max_images,
            random_seed=args.random_seed,
        )
        sample_suffix = (
            f"_n{manifest['image_count']}_seed{args.random_seed}"
            if manifest["image_count"]
            != manifest["complete_split_image_count"]
            else ""
        )
        path = args.output_dir / f"{dataset}{sample_suffix}.json"
        save_manifest(manifest, path)
        print(
            f"{dataset}: {manifest['image_count']} images, "
            f"{manifest['plate_count']} plates, "
            f"{manifest['fully_readable_plate_count']} fully readable, "
            f"{manifest['masked_plate_count']} masked -> {path.resolve()}"
        )
        for note in manifest.get("adapter_notes") or []:
            print(f"  NOTE: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

