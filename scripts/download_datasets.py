"""Download public European licence plate datasets listed in public_european_plate_detection_and_ocr_datasets.csv."""

import csv
import io
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

DATASETS_DIR = Path(__file__).resolve().parents[1] / "data/external"
CSV_PATH = DATASETS_DIR / "public_european_plate_detection_and_ocr_datasets.csv"

# Subset of the archive to extract for datasets that bundle many things together.
# Maps dataset name -> prefix inside the ZIP to keep (None = extract everything).
SUBDIR_FILTER: dict[str, str | None] = {
    "OpenALPR-EU": "benchmarks-master/endtoend/eu/",
    "UC3M-LP": None,
}


def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded / total_size * 100, 100)
        bar = "#" * int(pct / 2)
        sys.stdout.write(f"\r  [{bar:<50}] {pct:5.1f}%")
        sys.stdout.flush()


def _extract_zip(data: bytes, dest: Path, prefix_filter: str | None) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        members = zf.namelist()
        if prefix_filter:
            members = [m for m in members if m.startswith(prefix_filter)]
        for member in members:
            # Strip the leading prefix so files land directly in dest/
            rel = member[len(prefix_filter):] if prefix_filter else member
            if not rel or rel.endswith("/"):
                continue
            out_path = dest / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(out_path, "wb") as dst:
                dst.write(src.read())


def download_datasets(names: list[str] | None = None) -> None:
    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    for row in rows:
        name = row["Dataset"].strip()
        if names and name not in names:
            continue

        url = row.get("Download Link", "").strip()
        if not url:
            print(f"[{name}] No download link — skipping.")
            continue

        dest = DATASETS_DIR / name
        if dest.exists() and any(dest.iterdir()):
            print(f"[{name}] Already downloaded at {dest} — skipping.")
            continue

        dest.mkdir(parents=True, exist_ok=True)
        print(f"[{name}] Downloading from {url} ...")

        try:
            tmp_path, _ = urllib.request.urlretrieve(url, reporthook=_progress_hook)
            print()  # newline after progress bar
        except Exception as exc:
            print(f"\n[{name}] Download failed: {exc}")
            dest.rmdir()
            continue

        print(f"[{name}] Extracting ...")
        try:
            with open(tmp_path, "rb") as f:
                data = f.read()
            os.unlink(tmp_path)
            _extract_zip(data, dest, SUBDIR_FILTER.get(name))
            print(f"[{name}] Done -> {dest}")
        except Exception as exc:
            print(f"[{name}] Extraction failed: {exc}")


if __name__ == "__main__":
    # Optionally pass dataset names as CLI args, e.g.:
    #   python download_datasets.py UC3M-LP OpenALPR-EU
    requested = sys.argv[1:] or None
    download_datasets(requested)
