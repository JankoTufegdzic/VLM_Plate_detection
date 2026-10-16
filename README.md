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

GPU execution requires a compatible PyTorch/CUDA installation. Tesseract is a separate system executable: install it if using that backend and set `ocr.tesseract_executable` in `yolo_ocr_config.yaml` to its local path.

### 2. Prepare models and data

For VLM experiments, install and start [Ollama](https://ollama.com/), then pull the models selected in `config.yaml`. For example:

```bash
ollama pull qwen3-vl:8b-instruct
```

The configured endpoint is `http://localhost:11434`. Start with one model and a small image limit suited to your hardware.

Dataset images and YOLO `.pt` weights are excluded by `.gitignore`; obtain the required assets separately. Model identifiers and download locations are recorded in `license_plate_yolo_models.csv` and `license_plate_ocr_models.csv`.

**Set `data.images_dir` before running.** The VLM configuration currently points to `dataset/images`, while the YOLO and OCR configurations point to `dataset_for_yolo`. Use the same image collection for a matched comparison and check the saved-detection path in `yolo_ocr_config.yaml`.

### 3. Run a pilot

For a VLM pilot, copy `config.yaml` to `pilot_config.yaml`, select one model, set `data.max_images: 2`, and choose a separate `output.results_dir`:

```bash
python validate_dataset_naming.py dataset/images
python run_detection.py --config pilot_config.yaml
```

The default configuration enables both `one_stage` and `two_stage_count_conditioned`. Remove one entry from `inference.methods` to evaluate only one method. Results are saved incrementally; the default output directory is `results_vlm_prompt_ablation/`.

For the detector–OCR pipeline, run detection before recognition:

```bash
python run_yolo_analysis.py --model "MorseTechLab YOLO11x License Plate"
python run_yolo_ocr_analysis.py --models fastplateocr_cct_s_v2_global
```

The OCR script consumes the saved detector predictions specified by `data.yolo_results_json` in `yolo_ocr_config.yaml`.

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

Plate order, spaces, and hyphens are ignored when comparing registrations. Unreadable plates contribute to count metrics but do not supply text ground truth. See [DATASET_NAMING.txt](DATASET_NAMING.txt) for the full convention.

VLMs return structured JSON:

```json
{"plates": ["BG123AB", null, "BG777AS"]}
```

Each item represents one plate; `null` means unreadable and an empty list means no visible plates. Two-stage recognition uses the model's predicted count from the first stage.

## External validation and reproducibility

External adapters read OpenALPR-EU TXT annotations and UC3M-LP's official test split with JPG/JSON pairs. Obtain the native datasets and check their paths first:

```bash
# Prepare configurations and inspect commands without model inference
python run_external_validation.py --dataset all --max-images 2 --dry-run

# Execute a two-image pilot
python run_external_validation.py --dataset all --max-images 2
```

Outputs are written under `external_validation/`. UC3M-LP contains masked registration characters; its evaluation uses known-character recall and masked-pattern compatibility rather than scoring masked strings as complete transcription ground truth.

The repeated paper-table launcher defaults to ten inference repeats. Inspect its planned commands with:

```bash
python run_repeated_paper_tables.py --dry-run
```

A single invocation of `run_detection.py` is a single evaluation. Reproducing the paper requires the corresponding datasets, checkpoints, configurations, and repeated-run inputs. Some table workflows reference assets outside a fresh clone, including `uc3m_yolo_finetuning/`; inspect script paths before launching full runs. Local result directories ignored by Git are also absent from a fresh clone.

Additional guides:

- [Detailed experiment notes](docs/EXPERIMENTS.md) · inference methods, metrics, and reports. Check historical local paths against the current YAML files.
- [External model sweep](new_datasets_scripts/README.md).
- [Incremental evaluation-subset simulations](incremental_dataset_simulations/README.md).

## Repository map

| Path | Purpose |
|---|---|
| `src/` | Model wrappers, dataset adapters, evaluation, and reporting |
| `config.yaml` | Ollama models, prompts, inference methods, and VLM outputs |
| `yolo_config.yaml`, `yolo_ocr_config.yaml` | Detector and OCR settings |
| `run_detection.py` | VLM inference and evaluation |
| `run_yolo_analysis.py`, `run_yolo_ocr_analysis.py` | Detector–OCR evaluation |
| `run_external_validation.py` | External-dataset workflow |
| `run_repeated_paper_tables.py`, `run_table2.py`–`run_table5.py` | Paper-table workflows |
| `new_datasets_scripts/` | External model-sweep utilities |
| `incremental_annotation/` | Annotation-budget statistics and figures |
| `incremental_dataset_simulations/` | Nested evaluation-subset simulations |
| `results*/`, `repeated_*results/`, `yolo_results/` | Experiment outputs, where available |
| `v1_major_rev.tex`, `literature.bib` | Revision manuscript source and bibliography |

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
