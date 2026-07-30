# YOLO11x + OCR comparison

This pipeline uses the completed `MorseTechLab YOLO11x License Plate`
detections as fixed plate locations, crops every retained box, and runs the
recognition-only OCR models listed in `license_plate_ocr_models.csv`.

No training or fine-tuning is performed.

## Run

```powershell
.\.venv\Scripts\python.exe run_yolo_ocr_analysis.py
```

The Python packages are listed in `requirements.txt`. Tesseract additionally
needs the native Tesseract 5 executable; its path is configured in
`yolo_ocr_config.yaml`. The current machine is configured with
`C:/Program Files/Tesseract-OCR/tesseract.exe`.

Quick smoke test:

```powershell
.\.venv\Scripts\python.exe run_yolo_ocr_analysis.py --max-images 5
```

Run only selected backends:

```powershell
.\.venv\Scripts\python.exe run_yolo_ocr_analysis.py --models fastplateocr_cct_s_v2_global easyocr_english
```

Stable backend IDs:

- `fastplateocr_cct_s_v2_global`
- `paddleocr_en_ppocrv5_mobile_rec`
- `easyocr_english`
- `tesseract5_lstm_eng_best`

## Evaluation contract

- YOLO confidence threshold: `0.25`
- YOLO IoU threshold: `0.45`
- OCR confidence threshold: `0.0` (no filtering)
- Every YOLO detection remains one plate position.
- Empty or failed OCR becomes an unreadable (`null`) plate position.
- Plate order is ignored by the same global matching logic used for the VLMs.
- End-to-end time is saved YOLO detector inference time plus measured OCR
  recognition time. Model initialization and report generation are excluded.

## Outputs

Everything is written to
`yolo_results/morsetechlab_yolo11x/ocr_results`. Each OCR backend has a
separate directory with:

- `evaluation_summary.json`
- `raw_results.json`
- `per_image_results.csv`
- `per_crop_results.csv`
- `plate_recognition_report.xlsx`
- `annotated_images/`
- `crop_output_images/`
- `tables/`

The root directory also contains the shared crops, the OCR model comparison,
the VLM-vs-YOLO+OCR comparison, and a reproducibility manifest.

## Full VLM vs YOLO11x + OCR workbook

The concise cross-pipeline workbook contains only the summary table. To merge
all saved VLM and YOLO11x+OCR per-image rows into the same six-sheet report,
without rerunning inference, use:

```powershell
.\.venv\Scripts\python.exe merge_vlm_yolo_results.py
```

This creates `all_vlm_vs_yolo_ocr_results.xlsx` in the OCR results directory,
along with the merged raw JSON, summary JSON/CSV, a summary table PNG, and a
manifest. Every model is checked against the same 410 images from
`dataset_for_yolo` before the report is written.
