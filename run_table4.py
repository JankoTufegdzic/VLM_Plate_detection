#!/usr/bin/env python3
"""Export paper Table 4 from the already-completed repeated detections."""

from __future__ import annotations

import argparse
from pathlib import Path

from run_repeated_paper_tables import TABLE45_CSV, export_completed_detection_table


ROOT = Path(__file__).resolve().parent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / "repeated_table4_results")
    parser.add_argument("--source", type=Path, default=TABLE45_CSV)
    args = parser.parse_args()
    outputs = export_completed_detection_table(4, args.output_root, args.source)
    print("Table 4 exported without rerunning detection:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")
