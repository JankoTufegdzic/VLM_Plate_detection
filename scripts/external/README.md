# External dataset model sweep

This folder is an isolated launcher for the native datasets under
`data/external/`. It does not rename/copy dataset images and does not modify
the project's existing scripts or configuration files.

The default full run evaluates every active model and inference method from
`configs/config.yaml`, followed by exactly this second pipeline:

- `MorseTechLab YOLO11x License Plate`
- `FastPlateOCR cct-s-v2-global-model`

OpenALPR-EU ground truth comes from its tab-separated TXT annotations. UC3M-LP
uses the official `test.txt` split and same-stem JPG/JSON pairs. The two-letter
UC3M metadata prefix is excluded from plate text; GDPR `*` positions remain
masked and are scored with known-character and pattern-compatible metrics.

## Inspect annotations

```powershell
.\.venv\Scripts\python.exe scripts/external/inspect_datasets.py
```

## Check commands on two images

Use a separate output root for a smoke test so it cannot be mistaken for the
complete experiment:

```powershell
.\.venv\Scripts\python.exe scripts/external/run_all.py `
  --max-images 2 `
  --output-root results/external/smoke `
  --dry-run
```

Remove `--dry-run` to execute that smoke test.

## Run both complete datasets

```powershell
.\.venv\Scripts\python.exe scripts/external/run_all.py
```

The output hierarchy is:

```text
results/external/model_sweep/
|-- run_manifest.json
|-- openalpr_eu/
|   |-- manifest.json
|   |-- generated_configs/
|   |-- vlm/
|   |-- yolo/morsetechlab_yolo11x/
|   |-- yolo_ocr/fastplateocr_cct_s_v2_global/
|   |   `-- external_evaluation/
|   `-- comparison/
`-- uc3m_lp/
    |-- manifest.json
    |-- generated_configs/
    |-- vlm/
    |-- yolo/morsetechlab_yolo11x/
    |-- yolo_ocr/fastplateocr_cct_s_v2_global/
    |   `-- external_evaluation/
    `-- comparison/
```

Complete VLM, YOLO, and OCR result sets are skipped on a repeated command.
The new VLM worker also checkpoints every image and resumes only missing
model/method/image rows after an interruption. Use `--force` only when an
intentional full rerun is required. Individual stages or datasets can be
selected, for example:

```powershell
.\.venv\Scripts\python.exe scripts/external/run_all.py `
  --dataset openalpr_eu --steps yolo ocr

.\.venv\Scripts\python.exe scripts/external/run_all.py `
  --dataset openalpr_eu --steps compare
```

The full VLM sweep is large because both configured inference methods are run
for every image. Both the new VLM worker and the existing YOLO evaluator resume
completed per-image results/vlm/baseline automatically.
