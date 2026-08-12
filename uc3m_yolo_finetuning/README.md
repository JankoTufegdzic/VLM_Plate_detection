# UC3M-LP YOLO11x fine-tuning learning curve

This isolated experiment fine-tunes the local MorseTechLab YOLO11x license-plate
checkpoint on nested UC3M-LP training subsets. Existing project scripts and
results are not modified.

## Experimental design

- Official UC3M training split: 1,580 images.
- Fixed validation split: 158 images selected from the official training split.
- Nested training pool: 1,422 images.
- Training sizes: 50, 100, 150, 200, 400, 800, 1,200, and 1,422.
- Official test split: all 395 images, untouched until evaluation.
- Every size starts independently from the same MorseTechLab YOLO11x checkpoint.
- FastPlateOCR `cct-s-v2-global-model` remains frozen.
- All completed VLM predictions remain fixed comparison baselines.
- Random seed: 42; image size: 640; batch size: 2; maximum 30 epochs.

The JSON `imagePath` field in the downloaded UC3M archive is inconsistent with
the archive filenames. Preparation deliberately follows the official split and
same-stem JPG/JSON pairing, as the project's existing UC3M evaluator does.

## Start or resume

```powershell
.\uc3m_yolo_finetuning\start_experiment.ps1
```

The launcher is idempotent. If interrupted, run:

```powershell
.\uc3m_yolo_finetuning\continue_experiment.ps1
```

Existing completed sizes are skipped and an interrupted Ultralytics run resumes
from its `last.pt` checkpoint.

## Monitor

```powershell
.\uc3m_yolo_finetuning\status.ps1
```

Durable progress files:

- `results/experiment_status.json`
- `results/training_status.json`
- `results/training/nXXXX/progress.json`
- `results/experiment.log`

Final aggregate outputs are written under `results/aggregate/`.

## Repeat detections only

To evaluate the original checkpoint and all eight already fine-tuned paper
checkpoints 10 times without any additional training or dataset preparation:

```powershell
.\.venv\Scripts\python.exe uc3m_yolo_finetuning\run_repeated_detections.py
```

The command sequentially repeats YOLO detection, frozen FastPlateOCR
recognition, and metric calculation on the fixed 395-image UC3M-LP test split.
It is resumable and never calls `run_training.py` or `prepare_dataset.py`.

Inspect all commands without running inference:

```powershell
.\.venv\Scripts\python.exe uc3m_yolo_finetuning\run_repeated_detections.py --dry-run
```

For a short check using only the original and 50-image checkpoints:

```powershell
.\.venv\Scripts\python.exe uc3m_yolo_finetuning\run_repeated_detections.py `
  --repeats 2 --sizes 50 `
  --output-root uc3m_yolo_finetuning\repeated_detection_smoke_results
```

Final outputs under `repeated_detection_results/aggregate/` include:

- `repeat_metrics.csv`: every checkpoint and repeat;
- `detection_metrics_mean_sd.csv`: paper-ready mean $\pm$ sample SD;
- `detection_metrics_statistics.csv`: numeric means, SDs, and sample counts;
- `detection_metrics_mean_sd.json` and `.xlsx`: structured and spreadsheet
  versions of the same results.

Accuracy and localization metrics are reported as percentages. Because the
checkpoint and test set are fixed and inference is intended to be
deterministic, accuracy SDs may be zero; timing can still vary between repeats.
