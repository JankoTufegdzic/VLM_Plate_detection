# YOLO-OCR vs. Vision–Language Models

### Car-plate recognition under limited data availability

[![Paper](https://img.shields.io/badge/Paper-Electronics%202026-166534)](https://www.mdpi.com/2079-9292/15/18/4242)
[![DOI](https://img.shields.io/badge/DOI-10.3390%2Felectronics15184242-2563eb)](https://doi.org/10.3390/electronics15184242)
[![License](https://img.shields.io/badge/Code-Apache%202.0-555)](LICENSE)

Research code for **YOLO-OCR vs. Vision–Language Models Under Limited Data Availability: A Car-Plate Recognition Case Study**, published in *Electronics*, **15**(18), 4242 (2026).

**Janko Tufegdžić · Matija Dodović · Ana Ivković · Vladimir Jocović · Miloš Cvetanović**

The project compares a modular license-plate detector and OCR pipeline with locally hosted vision–language models (VLMs). It includes plate counting and transcription, external validation, repeated inference, and analyses of limited-data settings.

[Read the paper](https://www.mdpi.com/2079-9292/15/18/4242) · [Citation](#citation) · [Detailed experiment notes](docs/EXPERIMENTS.md)

## What is included

- **Detector–OCR evaluation:** YOLO11x with FastPlateOCR, PaddleOCR, EasyOCR, and Tesseract.
- **Local VLM evaluation:** Qwen3-VL, Qwen3.5, Ministral 3, Gemma 3, MiniCPM-V, and GLM-OCR through Ollama.
- **Prompt comparison:** one-stage recognition and two-stage, count-conditioned recognition.
- **External validation:** native OpenALPR-EU and UC3M-LP annotation adapters.
- **Reporting:** raw predictions, JSON/CSV summaries, Excel reports, character-level error analysis, and timing measurements.
- **Repeated experiments:** paper-table workflows, seed sweeps, and incremental evaluation-subset analyses.

The repository also contains development experiments. The published article defines the final protocol; the current default configuration additionally enables prompt-ablation runs.

## Getting started

### 1. Install dependencies

Use Python 3.10 or newer and a virtual environment:

```bash
git clone https://github.com/JankoTufegdzic/VLM__Plate_detection.git
cd VLM__Plate_detection
python -m venv .venv
```

Activate it using `.venv/Scripts/Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux/macOS, then install:

```bash
python -m pip install -r requirements.txt
```

GPU execution requires a compatible PyTorch/CUDA installation. Tesseract is a separate system executable: install it if using that backend and set `ocr.tesseract_executable` in `configs/yolo_ocr_config.yaml` to its local path.

### 2. Prepare models and data

For VLM experiments, install and start [Ollama](https://ollama.com/), then pull the models selected in `configs/config.yaml`. For example:

```bash
ollama pull qwen3-vl:8b-instruct
```

The configured endpoint is `http://localhost:11434`. Start with one model and a small image limit suited to your hardware.

Dataset images and YOLO `.pt` weights are excluded by `.gitignore`; obtain the required assets separately. Model identifiers and download locations are recorded in `configs/license_plate_yolo_models.csv` and `configs/license_plate_ocr_models.csv`.

The VLM, YOLO, and OCR configurations use `data/serbian/images` for matched comparisons. Set `data.images_dir` if using another collection, and check the saved-detection path in `configs/yolo_ocr_config.yaml`.

### 3. Run a pilot

For a VLM pilot, copy `configs/config.yaml` to `pilot_config.yaml`, select one model, set `data.max_images: 2`, and choose a separate `output.results_dir`:

```bash
python scripts/validate_dataset_naming.py data/serbian/images
python scripts/run_detection.py --config pilot_config.yaml
```

The default configuration enables both `one_stage` and `two_stage_count_conditioned`. Remove one entry from `inference.methods` to evaluate only one method. Results are saved incrementally; the default output directory is `results/vlm/prompt_ablation/`.

For the detector–OCR pipeline, run detection before recognition:

```bash
python scripts/run_yolo_analysis.py --model "MorseTechLab YOLO11x License Plate"
python scripts/run_yolo_ocr_analysis.py --models fastplateocr_cct_s_v2_global
```

The OCR script consumes the saved detector predictions specified by `data.yolo_results_json` in `configs/yolo_ocr_config.yaml`.

## Dataset annotation format

For the Serbian collection, filenames encode ground truth. Separate visible plates with `_`; an empty position represents a visible but unreadable plate.

| Filename | Annotation |
|---|---|
| `BG123AB.jpg` | One readable plate |
| `BG123AB_BG777AS.jpg` | Two readable plates |
| `BG123AB__BG777AS.jpg` | Three plates; the middle one is unreadable |
| `BG1678US__.png` | Three plates; only the first is readable |
| `--1.jpg` | One unreadable plate |
| `NONE.jpg` | No visible plates |
| `BG123AB--2.jpg` | Duplicate suffix; registration remains `BG123AB` |

Plate order, spaces, and hyphens are ignored when comparing registrations. Unreadable plates contribute to count metrics but do not supply text ground truth. See [DATASET_NAMING.txt](docs/DATASET_NAMING.txt) for the full convention.

VLMs return structured JSON:

```json
{"plates": ["BG123AB", null, "BG777AS"]}
```

Each item represents one plate; `null` means unreadable and an empty list means no visible plates. Two-stage recognition uses the model's predicted count from the first stage.

## External validation and reproducibility

External adapters read OpenALPR-EU TXT annotations and UC3M-LP's official test split with JPG/JSON pairs. Obtain the native datasets and check their paths first:

```bash
# Prepare configurations and inspect commands without model inference
python scripts/run_external_validation.py --dataset all --max-images 2 --dry-run

# Execute a two-image pilot
python scripts/run_external_validation.py --dataset all --max-images 2
```

Outputs are written under `results/external/validation/`. UC3M-LP contains masked registration characters; its evaluation uses known-character recall and masked-pattern compatibility rather than scoring masked strings as complete transcription ground truth.

The repeated paper-table launcher defaults to ten inference repeats. Inspect its planned commands with:

```bash
python scripts/run_repeated_paper_tables.py --dry-run
```

A single invocation of `scripts/run_detection.py` is a single evaluation. Reproducing the paper requires the corresponding datasets, checkpoints, configurations, and repeated-run inputs. Some table workflows reference assets outside a fresh clone, including `uc3m_yolo_finetuning/`; inspect script paths before launching full runs. Local result directories ignored by Git are also absent from a fresh clone.

Additional guides:

- [Detailed experiment notes](docs/EXPERIMENTS.md) · inference methods, metrics, and reports. Check historical local paths against the current YAML files.
- [External model sweep](scripts/external/README.md).
- [Incremental evaluation-subset simulations](scripts/incremental/README.md).

## Repository map

Run commands from the repository root: `python scripts/<script>.py`. Configuration values use paths relative to the repository root.

```text
.
|-- configs/                  # YAML settings and model registries
|-- data/                     # Local datasets (images are not distributed)
|   |-- serbian/
|   |-- external/
|   `-- negatives/
|-- docs/                     # Guides, dataset naming, and research notes
|-- paper/                    # Manuscript, bibliography, and working PDF
|-- results/
|   |-- vlm/                  # Baseline, subsets, prompt ablation, two-stage runs
|   |-- yolo/                 # Detection, OCR reports, and cached model assets
|   |-- repeated/             # Repeated paper-table experiments
|   |-- external/             # External validation, model sweep, and smoke tests
|   |-- incremental/          # Evaluation-subset simulations
|   |-- annotation/           # Annotation-budget figures and statistics
|   `-- runtime/              # Launcher logs and status records
|-- scripts/                  # Command-line entry points
|   |-- external/             # External model-sweep workflow
|   |-- incremental/          # Evaluation-subset simulation workflow
|   `-- annotation/           # Annotation-budget figures and statistics
`-- src/                      # Shared model, evaluation, and reporting code
```

The [layout migration record](docs/layout-migration.json) maps previous paths to their new locations. Existing raw predictions, reports, and historical manifests were moved without rewriting their contents; embedded historical paths may therefore refer to the former layout. For new runs, use the updated scripts and configurations rather than replaying archived generated commands directly.

## Citation

If you use this code or build on this study, please cite the published article:

```bibtex
@article{tufegdzic2026yoloocr,
  author  = {Tufegdžić, Janko and Dodović, Matija and Ivković, Ana and Jocović, Vladimir and Cvetanović, Miloš},
  title   = {{YOLO-OCR} vs. Vision--Language Models Under Limited Data Availability: A Car-Plate Recognition Case Study},
  journal = {Electronics},
  year    = {2026},
  volume  = {15},
  number  = {18},
  pages   = {4242},
  doi     = {10.3390/electronics15184242},
  url     = {https://www.mdpi.com/2079-9292/15/18/4242}
}
```

`4242` is the article number. [CITATION.cff](CITATION.cff) provides machine-readable metadata for GitHub's **Cite this repository** feature.

## License

Repository code is distributed under the [Apache License 2.0](LICENSE). Third-party datasets, model weights, and dependencies retain their respective licenses and terms.
