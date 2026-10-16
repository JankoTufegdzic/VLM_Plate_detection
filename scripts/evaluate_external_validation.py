#!/usr/bin/env python3
"""Create masked-aware text and box-localization external reports."""

from __future__ import annotations

# Support direct execution from the repository root: python scripts/<name>.py
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import json
from pathlib import Path

from src.external_evaluator import (
    evaluate_external_results,
    save_external_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with args.results.open("r", encoding="utf-8") as handle:
        results = json.load(handle)
    with args.manifest.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    summaries, per_image = evaluate_external_results(results, manifest)
    save_external_report(summaries, per_image, args.output_dir)
    print(
        f"External report: "
        f"{(args.output_dir / 'external_validation_report.xlsx').resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
