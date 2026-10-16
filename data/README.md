# Datasets

- `serbian/`: local Serbian collection; images live in `serbian/images/`.
- `external/`: native external datasets and their download metadata.
- `negatives/`: plate-negative collection notes and rejected examples.

Images are local assets and are excluded by `.gitignore`. Obtain datasets separately and respect their original terms. See [the filename annotation convention](../docs/DATASET_NAMING.txt).

Run the external dataset downloader from the repository root with `python scripts/download_datasets.py` after reviewing the sources in `external/public_european_plate_detection_and_ocr_datasets.csv`.
