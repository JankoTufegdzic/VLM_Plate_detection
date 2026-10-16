# Configuration

Run scripts from the repository root. Paths inside these YAML files are relative to that root, not to this directory.

- `config.yaml`: VLM recognition and prompt comparison.
- `config_two_stage.yaml`: two-stage inference configuration.
- `config_negatives.yaml`: plate-negative evaluation configuration.
- `yolo_config.yaml`: detector evaluation.
- `yolo_ocr_config.yaml`: OCR over saved detector predictions.
- `license_plate_*_models.csv`: model registries.

The default Serbian image path is `data/serbian/images`. Set model selection, image limits, asset paths, and a separate output directory before a pilot run. Configure the local Tesseract executable when using that backend.
