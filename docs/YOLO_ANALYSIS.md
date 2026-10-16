# YOLO license-plate analysis

`scripts/run_yolo_analysis.py` evaluates, without training or fine-tuning, every model
listed in `configs/license_plate_yolo_models.csv` on the 410 images in
`data/serbian/images/`.

Run the complete experiment:

```powershell
.\.venv\Scripts\python.exe scripts/run_yolo_analysis.py
```

The fixed default inference settings are confidence `0.25`, NMS IoU `0.45`,
and image size `640`. They can be changed in `configs/yolo_config.yaml`. The runner
uses CUDA automatically when available, warms up each model once outside the
reported timings, saves progress after every image, and resumes matching
completed work after interruption.

A command-line sample such as `--max-images 10` is isolated under
`results/yolo/samples/n10_seed42/`, so it cannot overwrite the full results/vlm/baseline.

YOLO11 and YOLOv8 checkpoints use the current Ultralytics runtime. The two
original YOLOv5 checkpoints use the legacy YOLOv5 inference runtime required
by their serialized architecture. Their source URLs and SHA-256 hashes are
recorded in `run_manifest.json`.

On an NVIDIA system, install a CUDA-enabled PyTorch build before
`requirements.txt`. For the CUDA 13.0 environment used for these results/vlm/baseline:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Every model gets a separate directory:

```text
results/yolo/
|-- model_comparison.json
|-- model_comparison.csv
|-- model_comparison.xlsx
|-- model_comparison.png
|-- run_manifest.json
|-- plate_specific_yolo11m/
|   |-- weights/
|   |-- raw_results.json
|   |-- evaluation_summary.json
|   |-- per_image_results.csv
|   |-- detections.csv
|   |-- yolo_detection_report.xlsx
|   |-- annotated_images/
|   `-- tables/
`-- ... one directory per remaining model
```

The annotated images show every retained plate box, confidence, expected and
detected plate counts, count-match status, and wall-clock inference time.
`tables/metrics_table.png` and paginated
`tables/per_image_results_*.png` make the numeric outputs directly viewable.

## Metric scope

The filename labels provide exact image-level plate counts, so the report
includes all VLM count, error, and timing metrics:

- good/count-correct output rate and counts;
- plate-count accuracy, MAE, sample SD, signed bias, and sample SD;
- total expected/detected plates and their difference;
- detected plates per image and sample SD;
- total, mean, sample-SD, median, and P95 wall latency;
- sequential throughput and inference error rate.

The report retains the VLM text metric fields, but records exact text match,
CER, and readable-plate recall as `N/A`. A YOLO object detector localizes an
object and does not read the registration, so assigning it OCR scores would
be misleading. Likewise, localization precision/recall and mAP are `N/A`
because `data/serbian/images` has no ground-truth bounding boxes.

The COCO baseline models are still run on every image. COCO has no
license-plate class, so car/truck boxes are saved only as raw all-class
detection counts and are not incorrectly counted as plate detections.
