# Incremental evaluation-subset simulations

This isolated workflow reuses completed raw predictions for the Serbian,
OpenALPR-EU, and UC3M-LP datasets. It performs no new inference, training, or
fine-tuning.

For each repeat, every dataset is shuffled once and evaluated on growing
prefixes of that order. The subsets are therefore nested: every image in a
smaller subset remains in all larger subsets from the same repeat. Serbian
sizes grow by 50 images; the external sizes use the corresponding exact
fractions of their complete datasets.

The default includes all six VLMs with both one-stage and count-conditioned
two-stage inference, plus MorseTechLab YOLO11x + FastPlateOCR. It runs 100
paired Monte Carlo repeats:

```powershell
.\.venv\Scripts\python.exe incremental_dataset_simulations\run_simulations.py
```

Quick validation run:

```powershell
.\.venv\Scripts\python.exe incremental_dataset_simulations\run_simulations.py `
  --repeats 3 --output-dir incremental_dataset_smoke_results
```

Use only one-stage VLM predictions when needed:

```powershell
.\.venv\Scripts\python.exe incremental_dataset_simulations\run_simulations.py `
  --methods one_stage --output-dir incremental_dataset_one_stage_results
```

Key outputs include the exact sample schedule, every repeat-level metric,
mean/SD/95% Monte Carlo intervals, paired VLM-minus-classical differences,
the reproducible image inclusion order for every repeat, an Excel workbook,
and sample-size curve plots.

## Interpretation boundary

These are evaluation sample-size curves. They quantify how accuracy estimates,
uncertainty, and model rankings change when fewer labeled test cases are
available. They are not training learning curves: all VLM, YOLO, and OCR models
are already pretrained and frozen. A claim specifically about learning from
limited training data would require retraining or fine-tuning controlled models
at each training-set size.
