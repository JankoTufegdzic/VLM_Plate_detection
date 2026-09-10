#!/usr/bin/env python3
"""Resumable end-to-end launcher with durable progress logging."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from checkpoint_retention import discard_checkpoints


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def append_log(path: Path, message: str) -> None:
    timestamped = f"[{utc_now()}] {message}\n"
    with path.open("a", encoding="utf-8", buffering=1) as handle:
        handle.write(timestamped)
    print(timestamped, end="", flush=True)


def run_command(command: list[str], log_path: Path, env: dict[str, str]) -> None:
    append_log(log_path, "RUN " + " ".join(command))
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        subprocess.run(
            command,
            cwd=REPOSITORY_ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sizes", type=int, nargs="*")
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument("--discard-checkpoints", action="store_true", help="Remove seed-sweep weights after verified evaluation; retain raw results")
    args = parser.parse_args()

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    log_path = output_root / "experiment.log"
    status_path = output_root / "experiment_status.json"
    python = str(Path(sys.executable).resolve())
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["YOLO_CONFIG_DIR"] = str((SCRIPT_DIR / ".ultralytics").resolve())
    env["MPLCONFIGDIR"] = str((SCRIPT_DIR / ".matplotlib").resolve())
    env["TORCH_HOME"] = str((SCRIPT_DIR / ".torch").resolve())

    status = {
        "status": "running",
        "started_at_utc": utc_now(),
        "updated_at_utc": utc_now(),
        "stage": "prepare",
        "current_size": None,
        "completed_sizes": [],
        "error": None,
        "pid": os.getpid(),
        "settings": vars(args) | {"output_root": str(output_root)},
    }
    if status_path.is_file():
        previous = json.loads(status_path.read_text(encoding="utf-8"))
        status["started_at_utc"] = previous.get("started_at_utc", status["started_at_utc"])
        status["completed_sizes"] = previous.get("completed_sizes", [])
    atomic_json(status, status_path)
    append_log(log_path, f"Experiment launcher PID={os.getpid()} started/resumed")

    try:
        run_command(
            [
                python, "-u", str(SCRIPT_DIR / "prepare_dataset.py"),
                "--seed", str(args.seed),
            ],
            log_path,
            env,
        )
        manifest = json.loads((SCRIPT_DIR / "prepared" / "manifest.json").read_text(encoding="utf-8"))
        if manifest["seed"] != args.seed:
            raise RuntimeError("Prepared dataset seed differs from the requested seed")
        snapshot_path = output_root / "prepared_manifest.json"
        if snapshot_path.is_file():
            snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
            for key in ("seed", "nested_training_order", "validation_ids", "test_ids", "records"):
                if snapshot[key] != manifest[key]:
                    raise RuntimeError(f"Prepared dataset differs from saved snapshot: {key}")
        else:
            atomic_json(manifest, snapshot_path)
        append_log(log_path, f"Verified dataset snapshot: {snapshot_path}")
        available_sizes = [int(value) for value in manifest["subset_sizes"]]
        sizes = args.sizes or available_sizes
        unknown = sorted(set(sizes) - set(available_sizes))
        if unknown:
            raise ValueError(f"Unknown prepared sizes: {unknown}")

        status["stage"] = "evaluate_baseline"
        status["updated_at_utc"] = utc_now()
        atomic_json(status, status_path)
        run_command(
            [python, "-u", str(SCRIPT_DIR / "evaluate_models.py"),
             "--output-root", str(output_root), "--only-baseline"],
            log_path,
            env,
        )
        run_command(
            [python, "-u", str(SCRIPT_DIR / "aggregate_results.py"),
             "--output-root", str(output_root)],
            log_path,
            env,
        )

        if args.discard_checkpoints:
            discard_checkpoints(output_root, 0)

        for size in sizes:
            status["stage"] = "training"
            status["current_size"] = size
            status["updated_at_utc"] = utc_now()
            atomic_json(status, status_path)
            run_command(
                [
                    python, "-u", str(SCRIPT_DIR / "run_training.py"),
                    "--output-root", str(output_root), "--sizes", str(size),
                    "--epochs", str(args.epochs), "--patience", str(args.patience),
                    "--batch", str(args.batch), "--imgsz", str(args.imgsz),
                    "--workers", str(args.workers), "--device", str(args.device),
                    "--seed", str(args.seed),
                ],
                log_path,
                env,
            )
            status["stage"] = "evaluation"
            status["updated_at_utc"] = utc_now()
            atomic_json(status, status_path)
            run_command(
                [python, "-u", str(SCRIPT_DIR / "evaluate_models.py"),
                 "--output-root", str(output_root), "--sizes", str(size), "--skip-baseline"],
                log_path,
                env,
            )
            run_command(
                [python, "-u", str(SCRIPT_DIR / "aggregate_results.py"),
                 "--output-root", str(output_root)],
                log_path,
                env,
            )
            if size not in status["completed_sizes"]:
                status["completed_sizes"].append(size)
            if args.discard_checkpoints:
                discard_checkpoints(output_root, size)
            status["current_size"] = None
            status["updated_at_utc"] = utc_now()
            atomic_json(status, status_path)

        status["status"] = "complete"
        status["stage"] = "complete"
        status["current_size"] = None
        status["updated_at_utc"] = utc_now()
        atomic_json(status, status_path)
        append_log(log_path, "EXPERIMENT COMPLETE")
        return 0
    except Exception as exc:
        status["status"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["updated_at_utc"] = utc_now()
        atomic_json(status, status_path)
        append_log(log_path, f"EXPERIMENT FAILED: {status['error']}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
