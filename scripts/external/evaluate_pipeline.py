#!/usr/bin/env python3
"""Create an external report while assigning a pipeline label in memory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.external_evaluator import (  # noqa: E402
    evaluate_external_results,
    save_external_report,
)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate one result file against a native manifest."
    )
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pipeline", required=True)
    args = parser.parse_args()

    results = load_json(args.results)
    manifest = load_json(args.manifest)
    if not isinstance(results, list):
        raise ValueError(f"Expected a JSON result list in {args.results}.")
    labeled_results = [dict(row, pipeline=args.pipeline) for row in results]
    summaries, per_image = evaluate_external_results(labeled_results, manifest)
    save_external_report(summaries, per_image, args.output_dir)
    print(
        f"External report: {args.output_dir / 'external_validation_report.xlsx'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
