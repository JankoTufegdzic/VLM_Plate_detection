#!/usr/bin/env python3
"""Make VLM method variants distinct inputs for the existing merge tool."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.utils import format_approach_name  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Qualify each VLM model name with its inference method."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a non-empty result list in {args.input}.")

    prepared = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Result row {index} is not an object.")
        model = row.get("model")
        method = row.get("method")
        if not isinstance(model, str) or not isinstance(method, str):
            raise ValueError(
                f"Result row {index} needs string model and method fields."
            )
        copied = dict(row)
        copied["base_model"] = model
        copied["inference_method"] = method
        copied["model"] = format_approach_name(model, method)
        # The method is now encoded exactly once in the model name. Keeping it
        # here would make the common evaluator append a second method suffix.
        copied["method"] = None
        prepared.append(copied)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(prepared, handle, ensure_ascii=False, indent=2)
    temporary_path.replace(args.output)
    print(f"Prepared {len(prepared)} VLM rows: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
