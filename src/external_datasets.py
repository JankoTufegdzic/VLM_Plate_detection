"""Adapters for the native OpenALPR-EU and UC3M-LP annotations."""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils import normalize_registration_text


OPENALPR_NAME = "openalpr_eu"
UC3M_NAME = "uc3m_lp"
SUPPORTED_EXTERNAL_DATASETS = (OPENALPR_NAME, UC3M_NAME)


def encode_plate_sequence(plates: list[str | None]) -> str:
    """Encode readable/unreadable plate positions for the common evaluator."""
    if not plates:
        return "NONE"
    if len(plates) == 1 and plates[0] is None:
        return "--1"
    return "_".join(plate or "" for plate in plates)


def _select_records(
    records: list[dict[str, Any]],
    max_images: int | None,
    random_seed: int,
) -> tuple[list[dict[str, Any]], str]:
    records = sorted(records, key=lambda record: record["filename"])
    if (
        max_images is not None
        and max_images > 0
        and max_images < len(records)
    ):
        records = random.Random(random_seed).sample(records, max_images)
        records.sort(key=lambda record: record["filename"])
        return records, f"random sample of {max_images} images (seed {random_seed})"
    return records, "complete dataset split"


def _openalpr_records(dataset_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    annotation_paths = sorted(dataset_dir.glob("*.txt"))
    if not annotation_paths:
        raise FileNotFoundError(
            f"No OpenALPR-EU TXT annotations found in {dataset_dir}."
        )

    for annotation_path in annotation_paths:
        plate_rows: list[dict[str, Any]] = []
        for line_number, line in enumerate(
            annotation_path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            if not line.strip():
                continue
            fields = line.split("\t")
            if len(fields) != 6:
                raise ValueError(
                    f"{annotation_path}:{line_number}: expected 6 "
                    f"tab-separated fields, found {len(fields)}."
                )
            image_name, x, y, width, height, plate_text = fields
            try:
                x_value, y_value, width_value, height_value = (
                    int(x),
                    int(y),
                    int(width),
                    int(height),
                )
            except ValueError as exc:
                raise ValueError(
                    f"{annotation_path}:{line_number}: invalid bounding box."
                ) from exc
            if width_value <= 0 or height_value <= 0:
                raise ValueError(
                    f"{annotation_path}:{line_number}: bounding-box width "
                    "and height must be positive."
                )
            normalized = normalize_registration_text(plate_text)
            if not normalized:
                raise ValueError(
                    f"{annotation_path}:{line_number}: empty registration."
                )
            plate_rows.append(
                {
                    "text": normalized,
                    "text_pattern": normalized,
                    "known_text": normalized,
                    "is_fully_readable": True,
                    "bbox_xyxy": [
                        x_value,
                        y_value,
                        x_value + width_value,
                        y_value + height_value,
                    ],
                }
            )

        if not plate_rows:
            raise ValueError(f"{annotation_path} contains no annotations.")
        image_names = {
            line.split("\t", 1)[0]
            for line in annotation_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        }
        if len(image_names) != 1:
            raise ValueError(
                f"{annotation_path} refers to multiple image filenames."
            )
        image_name = image_names.pop()
        image_path = dataset_dir / image_name
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Annotation {annotation_path.name} refers to missing "
                f"image {image_name}."
            )
        records.append(
            {
                "filename": image_name,
                "annotation_file": annotation_path.name,
                "ground_truth": encode_plate_sequence(
                    [plate["text"] for plate in plate_rows]
                ),
                "plates": plate_rows,
            }
        )
    return records


def _uc3m_pattern(lp_id: str) -> tuple[str, str, str]:
    """
    Return plate metadata code, masked registration pattern, and known text.

    UC3M-LP prefixes ``lp_id`` with two metadata letters describing plate
    type and lighting. Asterisks in the remaining value are GDPR masks.
    """
    if "-" not in lp_id:
        raise ValueError(f"UC3M-LP lp_id has no metadata separator: {lp_id!r}")
    metadata_code, raw_pattern = lp_id.split("-", 1)
    metadata_code = metadata_code.upper().strip()
    pattern = "".join(
        character
        for character in raw_pattern.upper()
        if character.isalnum() or character == "*"
    )
    known_text = pattern.replace("*", "")
    if len(metadata_code) != 2 or not pattern or not known_text:
        raise ValueError(f"Invalid UC3M-LP lp_id: {lp_id!r}")
    return metadata_code, pattern, known_text


def _polygon_to_box(points: list[list[int | float]]) -> list[float]:
    if len(points) < 3 or any(len(point) != 2 for point in points):
        raise ValueError(f"Invalid license-plate polygon: {points!r}")
    x_values = [float(point[0]) for point in points]
    y_values = [float(point[1]) for point in points]
    box = [min(x_values), min(y_values), max(x_values), max(y_values)]
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"Degenerate license-plate polygon: {points!r}")
    return box


def _uc3m_records(dataset_root: Path, split: str) -> tuple[list[dict[str, Any]], int]:
    split_dir = dataset_root / split
    split_file = dataset_root / f"{split}.txt"
    if not split_file.is_file() or not split_dir.is_dir():
        raise FileNotFoundError(
            f"Expected {split_file} and image directory {split_dir}."
        )

    identifiers = [
        line.strip()
        for line in split_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records: list[dict[str, Any]] = []
    image_path_mismatch_count = 0
    for identifier in identifiers:
        image_path = split_dir / f"{identifier}.jpg"
        annotation_path = split_dir / f"{identifier}.json"
        if not image_path.is_file() or not annotation_path.is_file():
            raise FileNotFoundError(
                f"Missing UC3M-LP image/annotation pair for {identifier}."
            )
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        declared_image = str(annotation.get("imagePath") or "")
        if Path(declared_image).stem != identifier:
            image_path_mismatch_count += 1

        plate_rows: list[dict[str, Any]] = []
        for lp in annotation.get("lps") or []:
            metadata_code, pattern, known_text = _uc3m_pattern(
                str(lp.get("lp_id") or "")
            )
            characters = "".join(
                normalize_registration_text(character.get("char_id")) or ""
                for character in (lp.get("characters") or [])
            )
            if characters != known_text:
                raise ValueError(
                    f"{annotation_path}: character labels {characters!r} "
                    f"do not match lp_id known text {known_text!r}."
                )
            polygon = lp.get("poly_coord") or []
            plate_rows.append(
                {
                    "text": None if "*" in pattern else known_text,
                    "text_pattern": pattern,
                    "known_text": known_text,
                    "is_fully_readable": "*" not in pattern,
                    "metadata_code": metadata_code,
                    "polygon": polygon,
                    "bbox_xyxy": _polygon_to_box(polygon),
                }
            )
        if not plate_rows:
            raise ValueError(f"{annotation_path} contains no license plates.")
        records.append(
            {
                "filename": image_path.name,
                "annotation_file": annotation_path.name,
                "declared_image_path": declared_image,
                "ground_truth": encode_plate_sequence(
                    [plate["text"] for plate in plate_rows]
                ),
                "plates": plate_rows,
            }
        )
    return records, image_path_mismatch_count


def build_external_manifest(
    dataset: str,
    *,
    repository_root: str | Path = ".",
    uc3m_split: str = "test",
    max_images: int | None = None,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Parse one downloaded dataset into the common validation manifest."""
    repository_root = Path(repository_root).resolve()
    if dataset == OPENALPR_NAME:
        images_dir = repository_root / "other_datasets" / "OpenALPR-EU"
        records = _openalpr_records(images_dir)
        source = {
            "name": "OpenALPR European benchmark",
            "split": "complete downloaded benchmark",
            "annotation_format": (
                "tab-separated image, x, y, width, height, registration"
            ),
            "url": "https://github.com/openalpr/benchmarks/tree/master/endtoend/eu",
        }
        adapter_notes: list[str] = []
    elif dataset == UC3M_NAME:
        dataset_root = (
            repository_root / "other_datasets" / "UC3M-LP" / "UC3M-LP"
        )
        images_dir = dataset_root / uc3m_split
        records, mismatch_count = _uc3m_records(
            dataset_root, uc3m_split
        )
        source = {
            "name": "UC3M-LP",
            "split": uc3m_split,
            "annotation_format": (
                "JSON plate polygons, metadata-prefixed masked lp_id, and "
                "visible-character boxes"
            ),
            "url": "https://github.com/ramajoballester/UC3M-LP",
            "dataset_doi": "https://doi.org/10.21950/OS5W4Z",
            "paper_doi": "https://doi.org/10.1016/j.robot.2023.104608",
        }
        adapter_notes = [
            (
                "The two letters before '-' in lp_id encode plate type and "
                "lighting conditions and are not registration characters."
            ),
            (
                "Asterisks are GDPR-masked character positions. Masked plates "
                "are count/localization ground truth but are not treated as "
                "fully readable strings."
            ),
            (
                f"The JSON imagePath stem differs from the paired archive "
                f"filename in {mismatch_count} record(s); the official split "
                "and same-stem JPG/JSON pairing are used, matching the "
                "dataset's conversion script."
            ),
        ]
    else:
        supported = ", ".join(SUPPORTED_EXTERNAL_DATASETS)
        raise ValueError(
            f"Unsupported external dataset {dataset!r}; choose {supported}."
        )

    complete_image_count = len(records)
    records, selection = _select_records(records, max_images, random_seed)
    plates = [
        plate for record in records for plate in record.get("plates") or []
    ]
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "source": source,
        "images_dir": str(images_dir.resolve()),
        "selection": selection,
        "random_seed": random_seed,
        "complete_split_image_count": complete_image_count,
        "image_count": len(records),
        "plate_count": len(plates),
        "fully_readable_plate_count": sum(
            bool(plate.get("is_fully_readable")) for plate in plates
        ),
        "masked_plate_count": sum(
            "*" in str(plate.get("text_pattern") or "") for plate in plates
        ),
        "adapter_notes": adapter_notes,
        "records": records,
    }


def save_manifest(manifest: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return path

