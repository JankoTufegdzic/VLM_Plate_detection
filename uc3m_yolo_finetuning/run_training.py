#!/usr/bin/env python3
"""Run resumable, independent UC3M-LP fine-tunes from one YOLO11x base."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from checkpoint_retention import results_retained


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(SCRIPT_DIR / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(SCRIPT_DIR / ".matplotlib"))
os.environ.setdefault("TORCH_HOME", str(SCRIPT_DIR / ".torch"))
DEFAULT_BASE = (
    REPOSITORY_ROOT
    / "yolo_results"
    / "morsetechlab_yolo11x"
    / "weights"
    / "license-plate-finetune-v1x.pt"
)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, default=SCRIPT_DIR / "prepared")
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--sizes", type=int, nargs="*")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from ultralytics import YOLO

    prepared = args.prepared.resolve()
    output_root = args.output_root.resolve()
    manifest = load_json(prepared / "manifest.json")
    available_sizes = [int(value) for value in manifest["subset_sizes"]]
    sizes = args.sizes or available_sizes
    unknown = sorted(set(sizes) - set(available_sizes))
    if unknown:
        raise ValueError(f"Sizes not present in prepared manifest: {unknown}")
    base_model = args.base_model.resolve()
    if not base_model.is_file():
        raise FileNotFoundError(base_model)

    status_path = output_root / "training_status.json"
    overall = {
        "status": "running",
        "started_at_utc": utc_now(),
        "updated_at_utc": utc_now(),
        "base_model": str(base_model),
        "base_model_sha256": sha256(base_model),
        "requested_sizes": sizes,
        "current_size": None,
        "completed_sizes": [],
        "failed_size": None,
        "error": None,
    }
    if status_path.is_file():
        previous = load_json(status_path)
        overall["started_at_utc"] = previous.get("started_at_utc", overall["started_at_utc"])
    atomic_json(overall, status_path)

    try:
        for size in sizes:
            run_dir = output_root / "training" / f"n{size:04d}"
            completion_path = run_dir / "training_complete.json"
            if completion_path.is_file() and (output_root / "evaluation" / f"n{size:04d}" / "checkpoints_removed.json").is_file():
                if not results_retained(output_root, size):
                    raise RuntimeError(f"Raw results changed after checkpoint removal for n={size}")
                print(f"SKIP n={size}: completed raw results retained; checkpoints discarded", flush=True)
                overall["completed_sizes"].append(size)
                overall["updated_at_utc"] = utc_now()
                atomic_json(overall, status_path)
                continue
            if completion_path.is_file() and (run_dir / "weights" / "best.pt").is_file():
                print(f"SKIP n={size}: completed checkpoint exists", flush=True)
                overall["completed_sizes"].append(size)
                overall["updated_at_utc"] = utc_now()
                atomic_json(overall, status_path)
                continue

            overall["current_size"] = size
            overall["updated_at_utc"] = utc_now()
            atomic_json(overall, status_path)
            started = time.perf_counter()
            last_checkpoint = run_dir / "weights" / "last.pt"
            is_resume = last_checkpoint.is_file()
            print(
                f"START n={size}, mode={'resume' if is_resume else 'independent from base'}, "
                f"epochs={args.epochs}, batch={args.batch}, imgsz={args.imgsz}",
                flush=True,
            )
            model = YOLO(str(last_checkpoint if is_resume else base_model))

            def on_train_epoch_end(trainer: Any, current_size: int = size) -> None:
                epoch = int(trainer.epoch) + 1
                progress = {
                    "status": "training",
                    "size": current_size,
                    "epoch": epoch,
                    "target_epochs": args.epochs,
                    "updated_at_utc": utc_now(),
                    "metrics": {
                        str(key): float(value)
                        for key, value in (trainer.metrics or {}).items()
                        if isinstance(value, (int, float))
                    },
                }
                atomic_json(progress, run_dir / "progress.json")
                print(f"PROGRESS n={current_size} epoch={epoch}/{args.epochs}", flush=True)

            model.add_callback("on_train_epoch_end", on_train_epoch_end)
            if is_resume:
                model.train(resume=True, save_period=-1)
            else:
                model.train(
                    data=manifest["data_yamls"][str(size)],
                    project=str(output_root / "training"),
                    name=f"n{size:04d}",
                    exist_ok=True,
                    epochs=args.epochs,
                    patience=args.patience,
                    batch=args.batch,
                    imgsz=args.imgsz,
                    device=args.device,
                    workers=args.workers,
                    optimizer="AdamW",
                    lr0=0.001,
                    lrf=0.01,
                    cos_lr=True,
                    warmup_epochs=3.0,
                    weight_decay=0.0005,
                    amp=True,
                    cache=False,
                    seed=args.seed,
                    deterministic=True,
                    close_mosaic=min(10, max(1, args.epochs // 3)),
                    save=True,
                    save_period=-1,
                    plots=True,
                    val=True,
                    verbose=True,
                )
            best = run_dir / "weights" / "best.pt"
            last = run_dir / "weights" / "last.pt"
            if not best.is_file() or not last.is_file():
                raise RuntimeError(f"Training finished without expected checkpoints in {run_dir}")
            completion = {
                "status": "complete",
                "size": size,
                "completed_at_utc": utc_now(),
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "base_model": str(base_model),
                "base_model_sha256": overall["base_model_sha256"],
                "best_checkpoint": str(best.resolve()),
                "last_checkpoint": str(last.resolve()),
                "data_yaml": manifest["data_yamls"][str(size)],
                "epochs_requested": args.epochs,
                "patience": args.patience,
                "batch": args.batch,
                "imgsz": args.imgsz,
                "seed": args.seed,
            }
            atomic_json(completion, completion_path)
            overall["completed_sizes"].append(size)
            overall["current_size"] = None
            overall["updated_at_utc"] = utc_now()
            atomic_json(overall, status_path)
            print(f"COMPLETE n={size}: {best}", flush=True)
    except Exception as exc:
        overall["status"] = "failed"
        overall["failed_size"] = overall.get("current_size")
        overall["error"] = f"{type(exc).__name__}: {exc}"
        overall["updated_at_utc"] = utc_now()
        atomic_json(overall, status_path)
        raise

    overall["status"] = "complete"
    overall["current_size"] = None
    overall["updated_at_utc"] = utc_now()
    atomic_json(overall, status_path)
    print("ALL TRAINING SIZES COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
