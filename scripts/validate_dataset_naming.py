#!/usr/bin/env python3
"""Proveri da li imena slika prate pravila iz DATASET_NAMING.txt."""

from __future__ import annotations

# Support direct execution from the repository root: python scripts/<name>.py
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import re
import sys
from pathlib import Path


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ONLY_UNREADABLE_PATTERN = re.compile(r"--(\d+)")
DUPLICATE_SUFFIX_PATTERN = re.compile(r"^(.*)--(\d+)$")


def parse_arguments() -> argparse.Namespace:
    """Učitaj putanju skupa podataka iz komandne linije."""
    parser = argparse.ArgumentParser(
        description=(
            "Proverava naming konvenciju slika i ispisuje svaki neispravan "
            "fajl sa razlogom."
        )
    )
    parser.add_argument(
        "dataset_dir",
        nargs="?",
        default='data/serbian/images',
        type=Path,
        help="Direktorijum za proveru (podrazumevano: data/serbian/images).",
    )
    return parser.parse_args()


def describe_invalid_characters(token: str) -> str:
    """Vrati pregled znakova koji nisu slovo ili cifra."""
    invalid = sorted({character for character in token
                      if not character.isalnum()})
    return ", ".join(repr(character) for character in invalid)


def validate_annotation(annotation: str) -> list[str]:
    """Proveri deo imena koji opisuje sve tablice na slici."""
    errors: list[str] = []

    if annotation == "NONE":
        return errors

    if annotation.upper() == "NONE":
        return ["NONE mora biti napisano velikim slovima"]

    if "NONE" in annotation.upper():
        return ["NONE je dozvoljeno samo kao kompletna oznaka slike"]

    only_unreadable = ONLY_UNREADABLE_PATTERN.fullmatch(annotation)
    if only_unreadable:
        if int(only_unreadable.group(1)) < 1:
            errors.append("oznaka nečitljive tablice mora biti --1 ili veća")
        return errors

    if not annotation:
        return ["nedostaje oznaka tablice"]

    positions = annotation.split("_")
    if len(positions) == 1 and positions[0] == "":
        return ["za jednu nečitljivu tablicu koristi --1"]

    for position, token in enumerate(positions, start=1):
        # Prazan segment je validna pozicija nečitljive tablice.
        if token == "":
            continue

        if token.isalnum() and token == token.upper():
            continue

        details: list[str] = []
        if token != token.upper():
            details.append("sadrži mala slova")
        if any(character.isspace() for character in token):
            details.append("sadrži razmak")

        invalid_characters = describe_invalid_characters(token)
        if invalid_characters:
            details.append(
                f"sadrži nedozvoljene znakove: {invalid_characters}"
            )

        if not details:
            details.append("dozvoljena su samo velika slova i cifre")

        errors.append(
            f"pozicija {position} ({token!r}) " + "; ".join(details)
        )

    return errors


def validate_filename(path: Path) -> list[str]:
    """Vrati sve greške naming konvencije za jedan fajl."""
    errors: list[str] = []

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        return [f"nepodržana ekstenzija; dozvoljeno: {supported}"]

    stem = path.stem
    if stem != stem.strip():
        errors.append("ime počinje ili se završava razmakom")

    # Samostalni --N označava jednu nečitljivu tablicu. Ne sme se tumačiti
    # kao duplicate suffix jer ispred sufiksa nema anotacije.
    if ONLY_UNREADABLE_PATTERN.fullmatch(stem):
        errors.extend(validate_annotation(stem))
        return errors

    duplicate_match = DUPLICATE_SUFFIX_PATTERN.fullmatch(stem)
    if duplicate_match:
        annotation = duplicate_match.group(1)
        duplicate_number = int(duplicate_match.group(2))
        if duplicate_number < 2:
            errors.append("duplicate suffix mora početi od --2")
    else:
        annotation = stem

    errors.extend(validate_annotation(annotation))
    return errors


def validate_dataset(dataset_dir: Path) -> tuple[int, list[tuple[Path, list[str]]]]:
    """Proveri sve fajlove i vrati ukupan broj i listu neispravnih."""
    files = sorted(
        (path for path in dataset_dir.iterdir() if path.is_file()),
        key=lambda path: path.name.casefold(),
    )
    invalid_files: list[tuple[Path, list[str]]] = []

    for path in files:
        errors = validate_filename(path)
        if errors:
            invalid_files.append((path, errors))

    return len(files), invalid_files


def count_files_starting_with(dataset_dir: Path, prefix: str) -> int:
    """Prebroj fajlove čija imena počinju zadatim tekstom."""
    normalized_prefix = prefix.casefold()
    return sum(
        1
        for path in dataset_dir.iterdir()
        if path.is_file() and path.name.casefold().startswith(normalized_prefix)
    )


def main() -> int:
    """Pokreni proveru i ispiši čitljiv izveštaj."""
    arguments = parse_arguments()
    dataset_dir = arguments.dataset_dir.resolve()

    if not dataset_dir.exists():
        print(f"GREŠKA: Direktorijum ne postoji: {dataset_dir}")
        return 2
    if not dataset_dir.is_dir():
        print(f"GREŠKA: Putanja nije direktorijum: {dataset_dir}")
        return 2

    total_files, invalid_files = validate_dataset(dataset_dir)
    screenshot_files = count_files_starting_with(dataset_dir, "Screenshot")

    print(f"Direktorijum: {dataset_dir}")

    if not invalid_files:
        print("REZULTAT: Sva imena su ispravna.")
        print()
        print(f"Provereno fajlova: {total_files}")
        print(f'Imena koja počinju sa "Screenshot": {screenshot_files}')
        print(f"Neispravnih fajlova: {len(invalid_files)}")
        return 0

    print()
    for path, errors in invalid_files:
        print(f"- {path.name}")
        for error in errors:
            print(f"    {error}")

    print()
    print(
        f"REZULTAT: {len(invalid_files)} od {total_files} fajlova "
        "ne prati naming konvenciju."
    )
    print()
    print(f"Provereno fajlova: {total_files}")
    print(f'Imena koja počinju sa "Screenshot": {screenshot_files}')
    print(f"Neispravnih fajlova: {len(invalid_files)}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
