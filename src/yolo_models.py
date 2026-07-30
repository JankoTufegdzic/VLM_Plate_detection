"""YOLO model registry, download helpers, and plate-class selection."""

from __future__ import annotations

import csv
import hashlib
import re
import shutil
import urllib.request
from pathlib import Path
from typing import Any


MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "MorseTechLab YOLO11n License Plate": {
        "slug": "morsetechlab_yolo11n",
        "filename": "license-plate-finetune-v1n.pt",
        "download_url": (
            "https://huggingface.co/morsetechlab/"
            "yolov11-license-plate-detection/resolve/main/"
            "license-plate-finetune-v1n.pt?download=true"
        ),
        "plate_specific": True,
        "framework": "Ultralytics YOLO11",
    },
    "MorseTechLab YOLO11s License Plate": {
        "slug": "morsetechlab_yolo11s",
        "filename": "license-plate-finetune-v1s.pt",
        "download_url": (
            "https://huggingface.co/morsetechlab/"
            "yolov11-license-plate-detection/resolve/main/"
            "license-plate-finetune-v1s.pt?download=true"
        ),
        "plate_specific": True,
        "framework": "Ultralytics YOLO11",
    },
    "MorseTechLab YOLO11m License Plate": {
        # Reuse the already completed medium-model directory from the first
        # CSV revision; the checkpoint itself is unchanged.
        "slug": "plate_specific_yolo11m",
        "filename": "license-plate-finetune-v1m.pt",
        "download_url": (
            "https://huggingface.co/morsetechlab/"
            "yolov11-license-plate-detection/resolve/main/"
            "license-plate-finetune-v1m.pt?download=true"
        ),
        "plate_specific": True,
        "framework": "Ultralytics YOLO11",
    },
    "MorseTechLab YOLO11l License Plate": {
        "slug": "morsetechlab_yolo11l",
        "filename": "license-plate-finetune-v1l.pt",
        "download_url": (
            "https://huggingface.co/morsetechlab/"
            "yolov11-license-plate-detection/resolve/main/"
            "license-plate-finetune-v1l.pt?download=true"
        ),
        "plate_specific": True,
        "framework": "Ultralytics YOLO11",
    },
    "MorseTechLab YOLO11x License Plate": {
        "slug": "morsetechlab_yolo11x",
        "filename": "license-plate-finetune-v1x.pt",
        "download_url": (
            "https://huggingface.co/morsetechlab/"
            "yolov11-license-plate-detection/resolve/main/"
            "license-plate-finetune-v1x.pt?download=true"
        ),
        "plate_specific": True,
        "framework": "Ultralytics YOLO11",
    },
    "Plate-specific YOLO11m": {
        "slug": "plate_specific_yolo11m",
        "filename": "license-plate-finetune-v1m.pt",
        "download_url": (
            "https://huggingface.co/morsetechlab/"
            "yolov11-license-plate-detection/resolve/main/"
            "license-plate-finetune-v1m.pt?download=true"
        ),
        "plate_specific": True,
        "framework": "Ultralytics YOLO11",
    },
    "Plate-specific YOLOv8m": {
        "slug": "plate_specific_yolov8m",
        "filename": "YOLOv8m_Iran_license_plate_detection.pt",
        "download_url": (
            "https://huggingface.co/shalchianmh/"
            "Iran_license_plate_detection_YOLOv8m/resolve/main/"
            "YOLOv8m_Iran_license_plate_detection.pt?download=true"
        ),
        "plate_specific": True,
        "framework": "Ultralytics YOLOv8",
    },
    "Plate-specific YOLOv5m": {
        "slug": "plate_specific_yolov5m",
        "filename": "best.pt",
        "download_url": (
            "https://huggingface.co/keremberke/"
            "yolov5m-license-plate/resolve/main/best.pt?download=true"
        ),
        "plate_specific": True,
        "framework": "Ultralytics YOLOv5",
    },
    "Baseline YOLO11m": {
        "slug": "baseline_yolo11m",
        "filename": "yolo11m.pt",
        "download_url": (
            "https://github.com/ultralytics/assets/releases/download/"
            "v8.3.0/yolo11m.pt"
        ),
        "plate_specific": False,
        "framework": "Ultralytics YOLO11 (COCO)",
    },
    "Baseline YOLOv8m": {
        "slug": "baseline_yolov8m",
        "filename": "yolov8m.pt",
        "download_url": (
            "https://github.com/ultralytics/assets/releases/download/"
            "v8.2.0/yolov8m.pt"
        ),
        "plate_specific": False,
        "framework": "Ultralytics YOLOv8 (COCO)",
    },
    "Baseline YOLOv5m": {
        "slug": "baseline_yolov5m",
        "filename": "yolov5m.pt",
        "download_url": (
            "https://github.com/ultralytics/yolov5/releases/download/"
            "v7.0/yolov5m.pt"
        ),
        "plate_specific": False,
        "framework": "Ultralytics YOLOv5 (COCO)",
    },
}


def load_selected_models(csv_path: str | Path) -> list[dict[str, Any]]:
    """Read the user's CSV and enrich every selected row with runtime details."""
    csv_path = Path(csv_path)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"No models were found in {csv_path}.")

    models: list[dict[str, Any]] = []
    for row in rows:
        name = (row.get("Model") or "").strip()
        if name not in MODEL_REGISTRY:
            supported = ", ".join(MODEL_REGISTRY)
            raise ValueError(
                f"Unsupported model {name!r} in {csv_path}. "
                f"Supported CSV names: {supported}"
            )
        model = {**row, **MODEL_REGISTRY[name], "name": name}
        models.append(model)
    return models


def download_file(url: str, destination: str | Path) -> Path:
    """Download *url* atomically unless the destination already exists."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 1_000_000:
        return destination

    partial_path = destination.with_suffix(destination.suffix + ".download")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "CV-Plate-Recognition-YOLO/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            with partial_path.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
        if partial_path.stat().st_size <= 1_000_000:
            raise RuntimeError(
                f"Downloaded file is unexpectedly small: {partial_path}"
            )
        partial_path.replace(destination)
    finally:
        partial_path.unlink(missing_ok=True)
    return destination


def sha256_file(path: str | Path) -> str:
    """Return a streaming SHA-256 digest for a local model file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_class_name(name: str) -> str:
    """Normalize a detector class name for plate-class matching."""
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def choose_plate_class_ids(
    names: dict[int, str] | list[str],
    *,
    plate_specific: bool,
) -> list[int]:
    """
    Select output classes that genuinely represent license plates.

    Plate-specific one-class checkpoints use their sole class even if its
    label is abbreviated. COCO baselines deliberately return no eligible
    class because COCO has no license-plate category; vehicle boxes must not
    be counted as plate boxes.
    """
    if isinstance(names, list):
        class_names = {index: name for index, name in enumerate(names)}
    else:
        class_names = {int(index): str(name) for index, name in names.items()}

    if not plate_specific:
        return []

    aliases = {
        "licenseplate",
        "licenceplate",
        "numberplate",
        "registrationplate",
        "vehicleregistrationplate",
        "vehicleplate",
        "plate",
        "lp",
    }
    matched = [
        index
        for index, name in class_names.items()
        if normalize_class_name(name) in aliases
        or (
            "plate" in normalize_class_name(name)
            and (
                "licen" in normalize_class_name(name)
                or "number" in normalize_class_name(name)
                or "registration" in normalize_class_name(name)
                or "vehicle" in normalize_class_name(name)
            )
        )
    ]
    if matched:
        return sorted(matched)
    if len(class_names) == 1:
        return list(class_names)
    raise ValueError(
        "The plate-specific checkpoint exposes multiple classes, but no "
        f"license-plate class could be identified: {class_names}"
    )
