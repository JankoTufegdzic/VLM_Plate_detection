#!/usr/bin/env python3
"""Convert UC3M-LP annotations into an isolated YOLO learning-curve dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent
DEFAULT_SOURCE = REPOSITORY_ROOT / "other_datasets" / "UC3M-LP" / "UC3M-LP"
DEFAULT_OUTPUT = SCRIPT_DIR / "prepared"
DEFAULT_SIZES = [50, 100, 150, 200, 400, 800, 1200]


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def hardlink(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != source.stat().st_size:
            raise ValueError(f"Existing hardlink target differs from source: {destination}")
        return
    os.link(source, destination)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_annotation(path: Path) -> dict[str, Any]:
    annotation = json.loads(path.read_text(encoding="utf-8"))
    width = int(annotation["imageWidth"])
    height = int(annotation["imageHeight"])
    labels: list[str] = []
    plates: list[dict[str, Any]] = []
    for plate in annotation.get("lps") or []:
        points = plate.get("poly_coord") or []
        if len(points) < 3 or any(len(point) != 2 for point in points):
            raise ValueError(f"Invalid polygon in {path}: {points!r}")
        xs = [max(0.0, min(float(point[0]), width)) for point in points]
        ys = [max(0.0, min(float(point[1]), height)) for point in points]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Degenerate polygon in {path}: {points!r}")
        x_center = ((x1 + x2) / 2.0) / width
        y_center = ((y1 + y2) / 2.0) / height
        box_width = (x2 - x1) / width
        box_height = (y2 - y1) / height
        labels.append(
            f"0 {x_center:.8f} {y_center:.8f} {box_width:.8f} {box_height:.8f}"
        )
        plates.append(
            {
                "lp_id": str(plate.get("lp_id") or ""),
                "polygon_point_count": len(points),
                "bbox_xyxy": [x1, y1, x2, y2],
                "character_count": len(plate.get("characters") or []),
            }
        )
    if not labels:
        raise ValueError(f"No plate annotations in {path}")
    return {
        "image_width": width,
        "image_height": height,
        "declared_image_path": str(annotation.get("imagePath") or ""),
        "labels": labels,
        "plates": plates,
    }


def write_list(path: Path, image_paths: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(item.resolve().as_posix() for item in image_paths) + "\n"
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-count", type=int, default=158)
    parser.add_argument("--sizes", type=int, nargs="*", default=DEFAULT_SIZES)
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    dataset = output / "dataset"
    train_ids = read_ids(source / "train.txt")
    test_ids = read_ids(source / "test.txt")
    if not 0 < args.validation_count < len(train_ids):
        raise ValueError("validation-count must leave at least one training image")

    shuffled = list(train_ids)
    random.Random(args.seed).shuffle(shuffled)
    validation_ids = sorted(shuffled[: args.validation_count])
    pool_order = shuffled[args.validation_count :]
    pool_count = len(pool_order)
    sizes = sorted({size for size in [*args.sizes, pool_count] if 0 < size <= pool_count})

    record_summaries: dict[str, dict[str, Any]] = {}
    mismatch_count = 0
    non_quad_count = 0
    for split, identifiers in (("train", train_ids), ("test", test_ids)):
        for identifier in identifiers:
            source_image = source / split / f"{identifier}.jpg"
            source_json = source / split / f"{identifier}.json"
            if not source_image.is_file() or not source_json.is_file():
                raise FileNotFoundError(f"Missing source pair for {split}/{identifier}")
            parsed = parse_annotation(source_json)
            if Path(parsed["declared_image_path"]).stem != identifier:
                mismatch_count += 1
            non_quad_count += sum(item["polygon_point_count"] != 4 for item in parsed["plates"])
            destination_image = dataset / "images" / split / source_image.name
            destination_label = dataset / "labels" / split / f"{identifier}.txt"
            hardlink(source_image, destination_image)
            destination_label.parent.mkdir(parents=True, exist_ok=True)
            destination_label.write_text("\n".join(parsed["labels"]) + "\n", encoding="utf-8")
            record_summaries[f"{split}/{identifier}"] = {
                "plate_count": len(parsed["plates"]),
                "declared_image_path": parsed["declared_image_path"],
                "source_annotation_sha256": sha256(source_json),
            }

    subsets = output / "subsets"
    validation_paths: list[Path] = []
    for identifier in validation_ids:
        validation_image = dataset / "images" / "val" / f"{identifier}.jpg"
        validation_label = dataset / "labels" / "val" / f"{identifier}.txt"
        hardlink(dataset / "images" / "train" / f"{identifier}.jpg", validation_image)
        hardlink(dataset / "labels" / "train" / f"{identifier}.txt", validation_label)
        validation_paths.append(validation_image)
    test_paths = [dataset / "images" / "test" / f"{identifier}.jpg" for identifier in test_ids]
    write_list(subsets / "val.txt", validation_paths)
    write_list(subsets / "test.txt", test_paths)

    yaml_paths: dict[str, str] = {}
    for size in sizes:
        train_paths = [dataset / "images" / "train" / f"{identifier}.jpg" for identifier in pool_order[:size]]
        train_list = subsets / f"train_{size:04d}.txt"
        write_list(train_list, train_paths)
        data_yaml = output / "data" / f"uc3m_n{size:04d}.yaml"
        data_yaml.parent.mkdir(parents=True, exist_ok=True)
        data_yaml.write_text(
            yaml.safe_dump(
                {
                    "path": dataset.resolve().as_posix(),
                    "train": train_list.resolve().as_posix(),
                    "val": (subsets / "val.txt").resolve().as_posix(),
                    "test": (subsets / "test.txt").resolve().as_posix(),
                    "names": {0: "License_Plate"},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        yaml_paths[str(size)] = str(data_yaml.resolve())

    # Reuse the project's native parser so external metrics have identical semantics.
    import sys

    if str(REPOSITORY_ROOT) not in sys.path:
        sys.path.insert(0, str(REPOSITORY_ROOT))
    from src.external_datasets import build_external_manifest

    test_manifest = build_external_manifest("uc3m_lp", repository_root=REPOSITORY_ROOT, uc3m_split="test")
    atomic_json(test_manifest, output / "test_manifest.json")

    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(source),
        "seed": args.seed,
        "official_train_images": len(train_ids),
        "training_pool_images": pool_count,
        "validation_images": len(validation_ids),
        "official_test_images": len(test_ids),
        "subset_sizes": sizes,
        "nested_training_order": pool_order,
        "validation_ids": validation_ids,
        "test_ids": test_ids,
        "data_yamls": yaml_paths,
        "same_stem_pairing_note": (
            "The official same-stem JPG/JSON pairing is used. The JSON imagePath field "
            "is inconsistent with the archive filenames and is not used for pairing."
        ),
        "declared_image_path_mismatches": mismatch_count,
        "non_quad_polygons_converted_by_enclosing_box": non_quad_count,
        "records": record_summaries,
    }
    atomic_json(manifest, output / "manifest.json")
    print(json.dumps({key: manifest[key] for key in (
        "official_train_images", "training_pool_images", "validation_images",
        "official_test_images", "subset_sizes", "declared_image_path_mismatches",
        "non_quad_polygons_converted_by_enclosing_box",
    )}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
