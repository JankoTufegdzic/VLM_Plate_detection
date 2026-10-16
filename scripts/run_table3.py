#!/usr/bin/env python3
"""Run only the ten repeated inference passes needed for paper Table 3."""

from __future__ import annotations

# Support direct execution from the repository root: python scripts/<name>.py
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    command = [
        str(Path(sys.executable).resolve()),
        "-u",
        str(ROOT / "scripts" / "run_repeated_paper_tables.py"),
        "--table",
        "3",
        *sys.argv[1:],
    ]
    raise SystemExit(subprocess.call(command, cwd=ROOT))
