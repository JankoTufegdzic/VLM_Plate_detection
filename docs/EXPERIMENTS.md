# VLM Plate Recognition - Model Comparison

Compare Ollama vision-language models on Serbian license-plate recognition.

## Dataset

Only the `data/serbian/` folder is required. Put one position per visible
plate in the filename and use `_` to separate positions. Leave a position
empty when the plate is visible but its registration cannot be read:

```text
data/serbian/BG123AB.jpg
data/serbian/BG123AB_BG777AS.jpg
data/serbian/BG1678US__.png
```

The `.jpg`, `.jpeg`, or `.png` extension is ignored when deriving ground
truth. Files such as `BG123AB.jpg` and `BG123AB.png` may both exist and both
mean one readable plate with registration `BG123AB`.

These filenames mean:

```text
BG123AB                       # one plate
BG123AB_BG777AS               # two plates
BG123AB__BG777AS              # three plates; the middle plate is unreadable
BG1678US__                    # three plates; only the first plate is readable
--1                           # one plate; its registration is unreadable
NONE                          # no visible license plates
BG123AB--2                    # duplicate image of the same plate
BG123AB_BG777AS--2            # duplicate image containing the same two plates
NONE--2                       # duplicate image with no visible plates
```

Spaces and hyphens are ignored by the accuracy check, so a model prediction
such as `BG 123-AB_BG 777-AS` correctly matches
`BG123AB_BG777AS.jpg`. Plate order is also ignored. A final duplicate suffix
such as `--2`, `--3`, or `--4` is ignored when deriving ground truth.
Unreadable positions do not participate in text accuracy or CER, but they do
participate in plate-count metrics. Use `NONE` only when there are zero visible
plates. When a filename consists only of a numeric suffix such as `--1`,
`--2`, or `--15`, it means one unreadable plate. By contrast, `BG123AB--2`
uses `--2` as a duplicate-image suffix because a plate sequence precedes it.
For an image such as `--1.jpg`, text match is reported as `N/A`; any text read
by the model cannot be verified and is not marked correct or incorrect. In a
mixed filename such as `BG123AB__`, only `BG123AB` participates in text
metrics, while all three positions participate in count metrics.

The `data/serbian/labels/` folder is not used and may be removed.

Validate image names before running an experiment:

```bash
python scripts/validate_dataset_naming.py
```

The default directory is `data/serbian/images`. A different directory can be passed
as the first argument. The script prints every invalid filename with its
reason and returns exit code `1` when any naming error is found.
Uppercase Serbian Latin letters `Č`, `Ć`, `Š`, `Ž`, and `Đ` are valid
registration characters.

## Project structure

```text
CV_Plate_recognition/
|-- configs/config.yaml
|-- scripts/run_detection.py
|-- scripts/run_external_validation.py
|-- scripts/prepare_external_validation.py
|-- scripts/evaluate_external_validation.py
|-- src/
|   |-- detector.py
|   |-- evaluator.py
|   |-- external_datasets.py
|   |-- external_evaluator.py
|   `-- utils.py
|-- data/serbian/                         # JPG/JPEG/PNG images
|-- data/external/                  # Native external datasets
`-- results/vlm/prompt_ablation/     # Created automatically
```

## Prerequisites

1. Install and run Ollama at `http://localhost:11434`.
2. Pull the configured models:

   ```bash
   ollama pull qwen3-vl:8b
   ollama pull gemma3:4b
   ollama pull minicpm-v:8b
   ollama pull llama3.2-vision:11b
   ```

3. Install Python 3.10+ dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Run detection

```bash
python scripts/run_detection.py
```

Use `python scripts/run_detection.py --config another_config.yaml` to run a generated
or alternative configuration.

The default prompt-ablation run creates
`results/vlm/prompt_ablation/plate_recognition_report.xlsx` with a model
summary and detailed per-image results/vlm/baseline.

This runs every configured model on each image and writes
`results/vlm/prompt_ablation/raw_results.json`. The script runs every image
unless `data.max_images` is configured. When the limit is smaller than the
dataset, images are selected randomly using `data.random_seed`. Keeping the
same seed makes model comparisons repeatable. Remove `max_images` (or set it
to `null`) to process every image.
Each completed image prints a readable result block containing its expected
filename label, raw model output, text match, plate count, elapsed time, and
error details when applicable. Results are saved after every image. Ollama
thinking mode is explicitly disabled (`think=False`), so models return only
their final output rather than a reasoning trace.

Models return structured JSON rather than filename syntax:

```json
{"plates": ["BG1300UH", null, "BG777AS"]}
```

Each list item represents one detected plate. A string is a readable
registration, `null` is an unreadable registration, and an empty list means
there are no visible plates. The raw JSON is stored in `raw_output`, the list
is stored in `plates`, and a filename-style value is generated internally only
for the existing evaluation functions.

## One-stage and count-conditioned two-stage inference

The default configuration evaluates two inference methods for every model:

```yaml
inference:
  methods:
    - one_stage
    - two_stage_count_conditioned
```

`one_stage` uses the original prompt to count and read plates in one request.
`two_stage_count_conditioned` sends the same preprocessed image twice:

1. Stage 1 returns only `{"plate_count": N}`.
2. The predicted `N` is inserted into the Stage 2 prompt.
3. Stage 2 is instructed to return exactly `N` readable strings or `null`
   placeholders.

The Stage 2 count always comes from Stage 1, never from the filename-derived
ground truth. This preserves a deployable experiment and exposes error
propagation when Stage 1 overcounts or undercounts.

Every two-stage raw result retains:

- `stage1_raw_output` and `stage1_plate_count`;
- `stage1_elapsed_seconds` and `stage2_elapsed_seconds`;
- `elapsed_seconds`, the sum of both VLM requests; and
- `count_consistent`, indicating whether the final list length equals the
  predicted Stage 1 count.

Summaries report each model/method pair separately. Two-stage summaries also
include Stage 1 structured-output success, count accuracy, MAE, bias,
overcount and undercount rates, final-output count consistency, conditional
good-output rates, and mean time for each stage. The Excel `Per Image` sheet
includes both raw stage outputs and both stage timings.

To run only one method, remove the other entry from `inference.methods`. The
default output directory is deliberately
`results/vlm/prompt_ablation/`, preserving the previous one-stage files in
`results/vlm/baseline/`.

If a model cannot load or Ollama becomes unreachable, the first failure is
saved as a fatal model error. Remaining images for that model are recorded as
skipped, and execution continues with the next configured model. Local
connection attempts time out after five seconds.

The same command performs the entire experiment:

1. Runs every configured model over the selected images.
2. Prints structured output and metrics for every image.
3. Prints cumulative metrics after each model.
4. Prints the final side-by-side comparison of every model.
5. Saves `raw_results.json` and `evaluation_summary.json` under the
   configured results/vlm/baseline directory.

Plate-count metrics include:

- `Good Output Rate`: fraction of images where the model reports the exact
  expected plate count and finds every readable ground-truth registration.
  The report also gives the corresponding `Good Outputs` and
  `Not Good Outputs` counts.
- `Count Acc`: fraction of images where the detected plate count is exact.
- `Count MAE`: mean absolute error in the number of detected plates.
- `Count Bias`: signed average count error; positive means over-detection and
  negative means under-detection.
- `GT Plates`: total ground-truth plate count, including unreadable positions.
- `Detected`: total number of plates reported by the model.
- `Text Img`: images containing at least one readable ground-truth
  registration. Text Exact and Mean CER use this count as their denominator.

The Excel `Per Image` sheet identifies every output as `GOOD` or `NOT GOOD`,
lists the registrations matched correctly and those missed or misread, and
reports `Readable Plate Success` as:

```text
exactly matched readable plates / expected readable plates
```

Unreadable ground-truth registrations are excluded from that percentage
because their text cannot be verified. They are still included in the expected
plate count and therefore affect the `GOOD`/`NOT GOOD` classification.

The workbook also contains:

- `Statistics`, with N, mean, sample standard deviation, and `mean ± SD` for
  per-image readable-plate success, CER, detected plate count, absolute and
  signed plate-count errors, and inference time;
- `Plate Errors`, which pairs each readable ground-truth plate with the closest
  prediction and lists substitutions, deletions, and insertions; and
- `1-Char Details`, which includes only equal-length GT/prediction plate pairs
  with exactly one different character; and
- `1-Char Statistics`, the final sheet, which ranks those character confusions
  overall and per model with counts and percentages.

After every model finishes, detection prints a cumulative summary with:

- Text exact accuracy and mean Character Error Rate.
- Readable-plate recall, including matched and expected registration totals.
- Plate-count accuracy, MAE, bias, and expected/detected totals.
- Error count and error rate.
- Total, mean, median, and P95 inference latency.
- Sequential throughput in images per minute.

The cumulative summaries are also saved after each model/method pair to
`evaluation_summary.json` under the configured results/vlm/baseline directory, so
completed metrics survive an interrupted run.

## External validation: OpenALPR-EU and UC3M-LP

The native external datasets are evaluated without renaming or copying their
images. Dataset adapters parse the paired OpenALPR-EU TXT files and the
official UC3M-LP `test.txt` split plus same-stem JPG/JSON pairs. Generated
manifests provide one fixed image subset and native ground truth to every
pipeline, so VLM and YOLO+OCR rows remain directly comparable.

First run a two-image smoke test:

```bash
python scripts/run_external_validation.py --dataset all --max-images 2
```

Then run both complete external datasets:

```bash
python scripts/run_external_validation.py --dataset all
```

The default workflow runs the configured VLMs and both prompt methods, frozen
MorseTechLab YOLO11x detection, every configured OCR backend, the common
result merger, and the external evaluator. Existing YOLO weights and OCR model
assets under `results/yolo/` are reused. No training or fine-tuning is
performed.

To validate one data/serbian or reduce a pilot to one VLM/OCR combination:

```bash
python scripts/run_external_validation.py --dataset openalpr_eu

python scripts/run_external_validation.py --dataset uc3m_lp --max-images 20 \
  --vlm-model qwen3-vl:8b-instruct --vlm-method one_stage \
  --ocr-model fastplateocr_cct_s_v2_global
```

On PowerShell, the multiline pilot can instead be entered on one line. Use
`--steps vlm`, `--steps yolo ocr`, or `--steps compare` to rerun selected
stages. `--dry-run` validates annotations, writes generated configurations,
and prints every command without starting model inference.

Outputs are isolated under:

```text
results/external/validation/
|-- manifests/
`-- results/vlm/baseline/
    |-- openalpr_eu/
    |   |-- vlm/
    |   |-- yolo/
    |   |-- yolo_ocr/
    |   `-- comparison/
    `-- uc3m_lp/
        `-- ...
```

The comparison directory contains the common merged workbook/JSON/CSV and:

- `external_validation_report.xlsx`;
- `external_validation_summary.csv`; and
- `external_validation_summary.json`.

OpenALPR-EU has complete text labels, so exact-match accuracy and CER are
reported. UC3M-LP prefixes each `lp_id` with two metadata letters describing
plate type and lighting; these letters are not part of the registration.
Every plate in its official test split contains one or more GDPR-masked `*`
positions, so full-string exact accuracy and CER are correctly reported as
N/A. For UC3M-LP the external report instead provides known-character recall,
masked-pattern compatibility, plate-count metrics, and YOLO localization
precision, recall, F1, AP50, and mean matched IoU at IoU 0.50. VLM
localization metrics are N/A because the configured VLM schema returns
count/text rather than coordinates.

## Configuration

`configs/config.yaml` controls model names, the recognition prompt, dataset path,
filename delimiter, output directory, and Ollama connection. The configured
8,192-token context accommodates image inputs that exceed Ollama's 4,096-token
default:

```yaml
data:
  images_dir: data/serbian
  filename_delimiter: "_"
  max_images: 10
  random_seed: 42

ollama:
  context_size: 8192
  max_image_dimension: 1920
```
