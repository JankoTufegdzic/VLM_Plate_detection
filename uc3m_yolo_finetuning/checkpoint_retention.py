"""Discard seed-sweep weights once their raw evaluation results are verified."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


UC3M = Path(__file__).resolve().parent


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def checked_root(output_root: Path) -> Path:
    root = output_root.resolve()
    if root.parent != UC3M or not re.fullmatch(r"results_seed\d+", root.name):
        raise ValueError(f"Checkpoint cleanup is restricted to UC3M seed directories: {root}")
    return root


def marker_path(root: Path, size: int) -> Path:
    return root / "evaluation" / f"n{size:04d}" / "checkpoints_removed.json"


def verified_results(root: Path, size: int) -> dict[str, str]:
    base = root / "evaluation" / f"n{size:04d}"
    detector = base / "yolo/morsetechlab_yolo11x/raw_results.json"
    ocr = base / "yolo_ocr/fastplateocr_cct_s_v2_global/raw_results.json"
    summary = ocr.parent / "external_evaluation/external_validation_summary.json"
    expected = {f"{name}.jpg" for name in read(root / "prepared_manifest.json")["test_ids"]}
    for path in (detector, ocr):
        rows = read(path)
        if len(rows) != len(expected) or {row["filename"] for row in rows} != expected or any(row.get("error") for row in rows):
            raise ValueError(f"Incomplete or failed raw evaluation: {path}")
    result = read(summary)[0]
    if result["n_errors"] != 0 or result["n_images"] != len(expected):
        raise ValueError(f"Incomplete or failed evaluation summary: {summary}")
    return {str(path.relative_to(root)): digest(path) for path in (detector, ocr, summary)}


def results_retained(output_root: Path, size: int) -> bool:
    root = checked_root(output_root)
    marker = marker_path(root, size)
    if not marker.is_file():
        return False
    record = read(marker)
    return record["status"] == "complete" and record["raw_result_sha256"] == verified_results(root, size)


def discard_checkpoints(output_root: Path, size: int) -> dict:
    root = checked_root(output_root)
    hashes = verified_results(root, size)
    if size and read(root / "training" / f"n{size:04d}" / "training_complete.json")["status"] != "complete":
        raise ValueError("Training must finish before checkpoint removal")
    marker = marker_path(root, size)
    if marker.exists() and results_retained(root, size):
        return read(marker)
    directories = [root / "evaluation" / f"n{size:04d}" / "yolo/morsetechlab_yolo11x/weights"]
    if size:
        directories.append(root / "training" / f"n{size:04d}" / "weights")
    targets = []
    for directory in directories:
        if not directory.resolve().is_relative_to(root):
            raise ValueError(f"Unsafe checkpoint directory: {directory}")
        for path in directory.glob("*.pt"):
            if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
                raise ValueError(f"Unsafe checkpoint path: {path}")
            targets.append(path)
    record = {"status": "pending", "requested_policy": "Keep raw results; retain no checkpoints",
              "size": size, "updated_at_utc": datetime.now(timezone.utc).isoformat(),
              "raw_result_sha256": hashes,
              "removed_checkpoints": [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size,
                                       "sha256": digest(p)} for p in targets]}
    marker.write_text(json.dumps(record, indent=2), encoding="utf-8")
    for path in targets:
        path.unlink()
    if hashes != verified_results(root, size):
        raise RuntimeError("Raw results changed during checkpoint cleanup")
    record["status"] = "complete"
    marker.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record
