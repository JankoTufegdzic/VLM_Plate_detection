#!/usr/bin/env python3
"""Run only the ten repeated inference passes needed for paper Table 2."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


if __name__ == "__main__":
    command = [
        str(Path(sys.executable).resolve()),
        "-u",
        str(ROOT / "run_repeated_paper_tables.py"),
        "--table",
        "2",
        *sys.argv[1:],
    ]
    raise SystemExit(subprocess.call(command, cwd=ROOT))
