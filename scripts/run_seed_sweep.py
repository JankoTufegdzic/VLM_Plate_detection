#!/usr/bin/env python3
"""Repeat the UC3M-LP annotation-budget study across several random subset orders.

Reviewer comment 2.2 asks for multiple random subset orders and training seeds, reported
as means with standard deviations. Each seed reshuffles the UC3M-LP training pool in
``prepare_dataset.py`` and retrains the detector at every requested budget, so the spread
across seeds captures both subset composition and optimisation variability.

The seeds must run SEQUENTIALLY: ``prepare_dataset.py`` always writes into the shared
``uc3m_yolo_finetuning/prepared`` directory, so two concurrent seeds would overwrite each
other's subsets. This script enforces that ordering and gives every seed its own results
directory, so a crash can be resumed without losing completed seeds.

usage:
    python scripts/run_seed_sweep.py                          # seeds 7, 13, 21 at 50/200/400/1422
    python scripts/run_seed_sweep.py --seeds 7 13 21 42       # explicit seeds
    python scripts/run_seed_sweep.py --sizes 50 200 400       # explicit budgets
    python scripts/run_seed_sweep.py --dry-run                # print the commands only
"""

from __future__ import annotations

# Support direct execution from the repository root: python scripts/<name>.py
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UC3M = ROOT / "uc3m_yolo_finetuning"
DEFAULT_SEEDS = [7, 13, 21]
DEFAULT_SIZES = [50, 200, 400, 1422]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="*", default=DEFAULT_SEEDS)
    parser.add_argument("--sizes", type=int, nargs="*", default=DEFAULT_SIZES)
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    python = str(Path(sys.executable).resolve())
    ledger = ROOT / 'results/runtime/seed_sweep_status.json'
    done: list[int] = []
    if ledger.is_file():
        done = json.loads(ledger.read_text(encoding="utf-8")).get("completed_seeds", [])
        if done:
            print(f"resuming; already completed seeds: {done}")

    for seed in args.seeds:
        if seed in done:
            print(f"[skip] seed {seed} already completed")
            continue
        output_root = UC3M / f"results_seed{seed:02d}"
        command = [
            python, "-u", str(UC3M / "run_all.py"),
            "--seed", str(seed),
            "--sizes", *[str(s) for s in args.sizes],
            "--output-root", str(output_root),
            "--device", str(args.device),
            "--epochs", str(args.epochs),
            "--patience", str(args.patience),
            "--discard-checkpoints",
        ]
        print(f"\n=== seed {seed} -> {output_root.name}")
        print("    " + " ".join(command))
        if args.dry_run:
            continue
        result = subprocess.call(command, cwd=str(ROOT))
        if result != 0:
            print(f"[ERROR] seed {seed} exited with {result}; stopping so it can be resumed")
            return result
        done.append(seed)
        ledger.write_text(
            json.dumps({"completed_seeds": done, "updated_at_utc": utc_now(),
                        "sizes": args.sizes}, indent=1),
            encoding="utf-8",
        )
    print("\nall requested seeds finished:", done)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
