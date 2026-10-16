#!/usr/bin/env python3
"""Validate and summarize the two native external dataset annotations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.external_datasets import (  # noqa: E402
    SUPPORTED_EXTERNAL_DATASETS,
    build_external_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Parse native annotations and print validation statistics."
    )
    parser.add_argument(
        "--dataset",
        action="append",
        choices=[*SUPPORTED_EXTERNAL_DATASETS, "all"],
        help="Dataset to inspect; repeat as needed (default: both).",
    )
    args = parser.parse_args()
    datasets = (
        list(SUPPORTED_EXTERNAL_DATASETS)
        if not args.dataset or "all" in args.dataset
        else list(dict.fromkeys(args.dataset))
    )

    for dataset in datasets:
        manifest = build_external_manifest(dataset, repository_root=REPOSITORY_ROOT)
        summary = {
            "dataset": dataset,
            "images_dir": manifest["images_dir"],
            "split": manifest["source"]["split"],
            "annotation_format": manifest["source"]["annotation_format"],
            "images": manifest["image_count"],
            "plates": manifest["plate_count"],
            "fully_readable_plates": manifest["fully_readable_plate_count"],
            "masked_plates": manifest["masked_plate_count"],
            "adapter_notes": manifest["adapter_notes"],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
