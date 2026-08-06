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
