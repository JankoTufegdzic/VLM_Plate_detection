#!/usr/bin/env python3
"""
run_detection.py
================
Batch detection script.

For every image in `data/plates/` and every model listed in `config.yaml`,
sends the image to Ollama, collects the raw prediction, and writes a combined
JSON results file to `results/raw_results.json`.

Usage::

    python run_detection.py [--config config.yaml] [--images-dir data/plates]
                            [--output results/raw_results.json]
                            [--models qwen3-vl:8b gemma3:4b]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from tqdm import tqdm

from src.detector import PlateDetector
from src.utils import list_images, load_ground_truth, save_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VLM plate detection across multiple models.")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML (default: config.yaml)")
    parser.add_argument("--images-dir", default=None, help="Override images directory from config")
    parser.add_argument("--output", default=None, help="Override output JSON path from config")
    parser.add_argument("--models", nargs="+", default=None, help="Override model list from config")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    models: list[str] = args.models or cfg["models"]
    images_dir = Path(args.images_dir or cfg["data"]["images_dir"])
    output_path = Path(args.output or f"{cfg['output']['results_dir']}/raw_results.json")
    prompt: str = cfg["prompt"]
    ollama_host: str = cfg["ollama"]["host"]
    ollama_timeout: int = cfg["ollama"]["timeout"]

    images = list_images(images_dir)
    if not images:
        print(f"[ERROR] No images found in '{images_dir}'. Please add plate images first.")
        sys.exit(1)

    print(f"Found {len(images)} image(s) and {len(models)} model(s).")
    print(f"Models: {models}")

    all_results: list[dict] = []

    for model in models:
        print(f"\n--- Model: {model} ---")
        detector = PlateDetector(model=model, prompt=prompt, host=ollama_host, timeout=ollama_timeout)

        for image_path in tqdm(images, desc=model, unit="img"):
            result = detector.detect(image_path)
            all_results.append(result)
            if result["error"]:
                tqdm.write(f"  [WARN] {image_path.name}: {result['error']}")

    save_results(all_results, output_path)
    print(f"\nResults saved to '{output_path}' ({len(all_results)} entries).")


if __name__ == "__main__":
    main()
