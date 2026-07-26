"""Utility helpers for image loading and result I/O."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from PIL import Image


def load_image_as_base64(image_path: str | Path) -> str:
    """Return a base64-encoded string of *image_path* (JPEG/PNG)."""
    path = Path(image_path)
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode("utf-8")


def load_ground_truth(gt_path: str | Path) -> dict[str, str]:
    """Load ground-truth labels and return a ``{filename: plate_text}`` dict."""
    path = Path(gt_path)
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {entry["filename"]: entry["text"] for entry in data["plates"]}


def list_images(images_dir: str | Path) -> list[Path]:
    """Return all JPEG/PNG images inside *images_dir*, sorted by name."""
    images_dir = Path(images_dir)
    extensions = {".jpg", ".jpeg", ".png"}
    return sorted(p for p in images_dir.iterdir() if p.suffix.lower() in extensions)


def save_results(results: list[dict], output_path: str | Path) -> None:
    """Persist *results* as a JSON file at *output_path*."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)


def load_results(results_path: str | Path) -> list[dict]:
    """Load previously saved results JSON."""
    with open(results_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def normalize_plate(text: str) -> str:
    """Upper-case and strip whitespace/hyphens for loose comparison."""
    return text.upper().replace("-", "").replace(" ", "").strip()
