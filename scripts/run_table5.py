#!/usr/bin/env python3
"""Export paper Table 5 from the already-completed repeated detections."""

from __future__ import annotations

# Support direct execution from the repository root: python scripts/<name>.py
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
from pathlib import Path

from scripts.run_repeated_paper_tables import TABLE45_CSV, export_completed_detection_table


ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / 'results/repeated/table5')
    parser.add_argument("--source", type=Path, default=TABLE45_CSV)
    args = parser.parse_args()
    outputs = export_completed_detection_table(5, args.output_root, args.source)
    print("Table 5 exported without rerunning detection:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")
