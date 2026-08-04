"""Utility helpers for image loading and result I/O."""

from __future__ import annotations

import base64
import io
import json
import re
import unicodedata
from pathlib import Path

from PIL import Image


def load_image_as_base64(
    image_path: str | Path,
    max_dimension: int | None = None,
) -> str:
    """Return a base64 image, resizing large inputs while preserving aspect."""
    path = Path(image_path)

    if max_dimension is not None:
        with Image.open(path) as image:
            if max(image.size) > max_dimension:
                image = image.convert("RGB")
                image.thumbnail(
                    (max_dimension, max_dimension),
                    Image.Resampling.LANCZOS,
                )
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=92)
                return base64.b64encode(buffer.getvalue()).decode("utf-8")

    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode("utf-8")


def load_ground_truth(gt_path: str | Path) -> dict[str, str]:
    """Load ground-truth labels and return a ``{filename: plate_text}`` dict."""
    path = Path(gt_path)
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {entry["filename"]: entry["text"] for entry in data["plates"]}


def load_ground_truth_manifest(
    manifest_path: str | Path,
) -> dict[str, str]:
    """Load a native-dataset validation manifest as filename ground truth."""
    path = Path(manifest_path)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    records = data.get("records") if isinstance(data, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError(
            f"{path} must contain a non-empty 'records' list."
        )

    ground_truth: dict[str, str] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{path}: record {index} is not an object.")
        filename = record.get("filename")
        reference = record.get("ground_truth")
        if not isinstance(filename, str) or not filename:
            raise ValueError(
                f"{path}: record {index} has no valid filename."
            )
        if not isinstance(reference, str):
            raise ValueError(
                f"{path}: record {index} has no ground_truth string."
            )
        if filename in ground_truth:
            raise ValueError(f"{path}: duplicate filename {filename!r}.")
        ground_truth[filename] = reference
    return ground_truth


def dataset_images_and_ground_truth(
    images_dir: str | Path,
    *,
    delimiter: str = "_",
    ground_truth_manifest: str | Path | None = None,
) -> tuple[list[Path], dict[str, str]]:
    """
    Resolve images and labels from filenames or an external-data manifest.

    A manifest also acts as an explicit evaluation subset: unrelated images
    in the same native dataset directory are not included.
    """
    all_images = list_images(images_dir)
    if ground_truth_manifest is None:
        return all_images, ground_truth_from_filenames(
            {image.name for image in all_images},
            delimiter,
        )

    ground_truth = load_ground_truth_manifest(ground_truth_manifest)
    images_by_name = {image.name: image for image in all_images}
    missing_images = sorted(set(ground_truth) - set(images_by_name))
    if missing_images:
        preview = ", ".join(missing_images[:5])
        raise ValueError(
            f"Ground-truth manifest refers to {len(missing_images)} missing "
            f"image(s) in {images_dir}: {preview}"
        )
    images = [images_by_name[filename] for filename in sorted(ground_truth)]
    return images, ground_truth


def list_images(images_dir: str | Path) -> list[Path]:
    """Return all JPEG/PNG images inside *images_dir*, sorted by name."""
    images_dir = Path(images_dir)
    extensions = {".jpg", ".jpeg", ".png"}
    return sorted(p for p in images_dir.iterdir() if p.suffix.lower() in extensions)


def ground_truth_from_filenames(
    filenames: list[str] | set[str],
    delimiter: str = "_",
) -> dict[str, str]:
    """
    Build one or more plate labels from image names.

    For example, ``BG123AB_BG777AS.jpg`` becomes
    ``BG123AB_BG777AS`` (two plates). The original filename remains the
    dictionary key so it matches detection results.
    """
    if not delimiter:
        raise ValueError("The filename delimiter cannot be empty.")

    ground_truth: dict[str, str] = {}
    for filename in filenames:
        stem = Path(filename).stem.strip()
        if re.fullmatch(r"--\d+", stem):
            # A name containing only the suffix marker represents one
            # unreadable plate. It is not a duplicate suffix because no plate
            # sequence precedes it.
            annotation = stem
        else:
            annotation = re.sub(r"--\d+$", "", stem).strip()
        if delimiter != "_":
            annotation = annotation.replace(delimiter, "_")
        ground_truth[filename] = annotation
    return ground_truth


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


def format_approach_name(model: str, method: str | None = None) -> str:
    """Return a stable report label for one model/inference-method pair."""
    if not method:
        return model
    readable_method = method.replace("_", " ")
    return f"{model} [{readable_method}]"


def normalize_plate(text: str) -> str:
    """
    Normalize the readable plates in an encoded plate sequence.

    Formatting and plate order are ignored, so ``BG 123-AB_NS 456-CD`` and
    ``NS456CD_BG123AB`` compare equally. Unreadable ``__`` placeholders do
    not participate in text comparison; they are included by
    :func:`count_plates`.
    """
    readable_plates, _total_count = parse_plate_sequence(text)
    if not readable_plates:
        return "NONE"

    return "_".join(sorted(readable_plates))


def normalize_registration_text(text: str | None) -> str:
    """Normalize one registration while preserving Unicode letters and digits."""
    value = unicodedata.normalize("NFC", (text or "").upper())
    return "".join(character for character in value if character.isalnum())


def count_plates(text: str) -> int:
    """Count readable and unreadable plates in an encoded plate sequence."""
    _readable_plates, total_count = parse_plate_sequence(text)
    return total_count


def canonicalize_model_output(text: str) -> str:
    """
    Remove invalid ``NONE`` tokens from an otherwise non-empty plate sequence.

    ``NONE`` is valid only as the complete output. For example,
    ``BG1300UH_NONE`` becomes ``BG1300UH``. The raw model response is retained
    separately by the detector.
    """
    value = (text or "").strip()
    if not value:
        return value

    no_plate_tokens = {"NONE", "NOPLATE", "NOPLATES"}
    compact_value = re.sub(r"[\s-]+", "", value.upper())
    if compact_value in no_plate_tokens:
        return "NONE"

    tokens = value.split("_")
    filtered_tokens = [
        token
        for token in tokens
        if re.sub(r"[\s-]+", "", token.upper()) not in no_plate_tokens
    ]
    return "_".join(filtered_tokens) if filtered_tokens else "NONE"


def parse_structured_model_output(
    text: str,
) -> tuple[list[str | None], str]:
    """
    Parse ``{"plates": ["BG123AB", null]}`` into a plate list and the
    filename-style representation used internally by existing metrics.
    """
    if not text or not text.strip():
        raise ValueError(
            "Model returned an empty response. Use a non-thinking/instruct "
            "model variant for structured output."
        )

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model returned invalid JSON: {exc}") from exc

    if not isinstance(data, dict) or not isinstance(data.get("plates"), list):
        raise ValueError('Model output must be an object containing a "plates" list.')

    plates: list[str | None] = []
    for index, value in enumerate(data["plates"], start=1):
        if value is None:
            plates.append(None)
            continue
        if not isinstance(value, str):
            raise ValueError(f"Plate {index} must be a string or null.")

        registration = normalize_registration_text(value)
        if not registration:
            raise ValueError(
                f"Plate {index} has empty text; use null when it is unreadable."
            )
        plates.append(registration)

    if not plates:
        encoded = "NONE"
    elif len(plates) == 1 and plates[0] is None:
        encoded = "--1"
    else:
        encoded = "_".join(plate or "" for plate in plates)

    return plates, encoded


def parse_plate_count_output(text: str) -> int:
    """Parse ``{"plate_count": 2}`` and return a non-negative integer."""
    if not text or not text.strip():
        raise ValueError("Model returned an empty plate-count response.")

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Model returned invalid plate-count JSON: {exc}"
        ) from exc

    if not isinstance(data, dict) or set(data) != {"plate_count"}:
        raise ValueError(
            'Plate-count output must contain only the "plate_count" field.'
        )

    plate_count = data["plate_count"]
    if isinstance(plate_count, bool) or not isinstance(plate_count, int):
        raise ValueError('"plate_count" must be an integer.')
    if plate_count < 0:
        raise ValueError('"plate_count" must be non-negative.')
    return plate_count


def parse_plate_sequence(text: str) -> tuple[list[str], int]:
    """
    Parse plate positions separated by ``_``.

    Every segment is one detected plate. A non-empty segment contains a
    readable registration, while an empty segment represents an unreadable
    plate.

    Examples:

    - ``BG123AB_BG777AS``: two readable plates
    - ``BG123AB__BG777AS``: three plates; the middle one is unreadable
    - ``BG1678US__``: three plates; only the first one is readable
    - ``--1`` (or another numeric suffix): one unreadable plate
    - ``NONE``: zero plates
    """
    value = (text or "").upper().strip()
    if re.fullmatch(r"--\d+", value):
        return [], 1

    compact_value = re.sub(r"[\s-]+", "", value)
    if not value or compact_value in {"NONE", "NOPLATE", "NOPLATES"}:
        return [], 0

    readable_plates: list[str] = []
    plate_tokens = value.split("_")
    total_count = 0
    unreadable_tokens = {"UNREADABLE", "UNKNOWN", "ILLEGIBLE"}

    for token in plate_tokens:
        normalized = normalize_registration_text(token)
        if normalized in {"NONE", "NOPLATE", "NOPLATES"}:
            # NONE is meaningful only when it is the complete response,
            # handled above. Ignore it when a model mixes it with plates.
            continue

        total_count += 1
        if not normalized:
            continue
        if normalized not in unreadable_tokens:
            readable_plates.append(normalized)

    return readable_plates, total_count
