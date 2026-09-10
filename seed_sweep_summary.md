# UC3M-LP multi-seed budget study

Experiment wall-clock duration: 6:42:00.236391 (UTC 2026-09-09T14:34:45.274170+00:00 to 2026-09-09T21:16:45.510561+00:00, including the checkpoint-policy restart). Sources: each seed's experiment_status.json.
All three seeds completed all four training budgets and the baseline. All 15 evaluations contain 395 test images and zero reported inference errors.
Logs contain 39 download-retry messages for the auxiliary YOLO26n AMP-check model and 13 skipped AMP checks. Training continued with amp=True; these were not inference failures. Per-seed counts and original messages are preserved in aggregate/seed_sweep_log_audit.json.
Three seeds (7, 13, 21); four training budgets (50, 200, 400, 1422) plus the original-checkpoint baseline (0).
All rates are fractions on [0, 1]; MAE is plates/image. SD is sample SD (ddof=1), computed from the three stored per-seed values.
Seed changes affect training-subset membership/order, the validation split, and optimisation. The official test set is identical across seeds.
This covers three seeds, rather than the reviewer's example of five, and four of the eight published budgets. It is descriptive variability evidence, not a significance test of the crossover.
Periodic epoch checkpoints were disabled during seed 7, budget 200, which resumed from a verified last.pt checkpoint. After the sweep, the user requested raw results only: all seed-sweep checkpoints, including best.pt, last.pt, periodic snapshots and evaluation hard links, were removed after verifying the raw results. Removal records and SHA-256 hashes are in each evaluation/nNNNN/checkpoints_removed.json. Future seed sweeps discard temporary weights after each verified evaluation.

Localization uses the official test boxes and saved detections retained at confidence 0.25 (NMS IoU 0.45). AP50 reproduces the repository evaluator exactly. AP50-95 averages the same integral precision-envelope AP over IoU 0.50:0.05:0.95; these are not the training-validation metrics or a separate low-confidence COCO evaluation.

## Budget 0 (baseline)

| Metric | Seed 7 | Seed 13 | Seed 21 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| Plate-count accuracy | 0.88100000 | 0.88100000 | 0.88100000 | 0.88100000 | 0.00000000 |
| MAE (plates/image) | 0.14430000 | 0.14430000 | 0.14430000 | 0.14430000 | 0.00000000 |
| KCR | 0.88490000 | 0.88490000 | 0.88490000 | 0.88490000 | 0.00000000 |
| MPC | 0.01430000 | 0.01430000 | 0.01430000 | 0.01430000 | 0.00000000 |
| Precision at IoU 0.50 | 0.90170000 | 0.90170000 | 0.90170000 | 0.90170000 | 0.00000000 |
| Recall at IoU 0.50 | 0.85950000 | 0.85950000 | 0.85950000 | 0.85950000 | 0.00000000 |
| mAP50 (one class) | 0.83870000 | 0.83870000 | 0.83870000 | 0.83870000 | 0.00000000 |
| mAP50-95 (one class) | 0.27803045 | 0.27803045 | 0.27803045 | 0.27803045 | 0.00000000 |

## Budget 50

| Metric | Seed 7 | Seed 13 | Seed 21 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| Plate-count accuracy | 0.78730000 | 0.83040000 | 0.78990000 | 0.80253333 | 0.02416823 |
| MAE (plates/image) | 0.23540000 | 0.20250000 | 0.24560000 | 0.22783333 | 0.02252428 |
| KCR | 0.92390000 | 0.91540000 | 0.92760000 | 0.92230000 | 0.00625540 |
| MPC | 0.01020000 | 0.01830000 | 0.01830000 | 0.01560000 | 0.00467654 |
| Precision at IoU 0.50 | 0.85870000 | 0.89820000 | 0.84980000 | 0.86890000 | 0.02576179 |
| Recall at IoU 0.50 | 0.94090000 | 0.93480000 | 0.94500000 | 0.94023333 | 0.00513258 |
| mAP50 (one class) | 0.93440000 | 0.92730000 | 0.93550000 | 0.93240000 | 0.00445084 |
| mAP50-95 (one class) | 0.69975858 | 0.68777213 | 0.67483252 | 0.68745441 | 0.01246607 |

## Budget 200

| Metric | Seed 7 | Seed 13 | Seed 21 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| Plate-count accuracy | 0.84560000 | 0.87850000 | 0.85570000 | 0.85993333 | 0.01685359 |
| MAE (plates/image) | 0.20000000 | 0.13670000 | 0.17220000 | 0.16963333 | 0.03172796 |
| KCR | 0.96340000 | 0.95770000 | 0.94300000 | 0.95470000 | 0.01052568 |
| MPC | 0.00810000 | 0.01430000 | 0.01020000 | 0.01086667 | 0.00315331 |
| Precision at IoU 0.50 | 0.86780000 | 0.90360000 | 0.89900000 | 0.89013333 | 0.01947751 |
| Recall at IoU 0.50 | 0.97560000 | 0.97350000 | 0.96130000 | 0.97013333 | 0.00772161 |
| mAP50 (one class) | 0.97010000 | 0.96930000 | 0.95440000 | 0.96460000 | 0.00884251 |
| mAP50-95 (one class) | 0.78963232 | 0.79418079 | 0.77763663 | 0.78714991 | 0.00854687 |

## Budget 400

| Metric | Seed 7 | Seed 13 | Seed 21 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| Plate-count accuracy | 0.87850000 | 0.90130000 | 0.88100000 | 0.88693333 | 0.01250453 |
| MAE (plates/image) | 0.14430000 | 0.11900000 | 0.13670000 | 0.13333333 | 0.01298165 |
| KCR | 0.96790000 | 0.96420000 | 0.95400000 | 0.96203333 | 0.00719884 |
| MPC | 0.01830000 | 0.01220000 | 0.00610000 | 0.01220000 | 0.00610000 |
| Precision at IoU 0.50 | 0.89630000 | 0.92310000 | 0.91550000 | 0.91163333 | 0.01381207 |
| Recall at IoU 0.50 | 0.98570000 | 0.97760000 | 0.97150000 | 0.97826667 | 0.00712344 |
| mAP50 (one class) | 0.98110000 | 0.97410000 | 0.96600000 | 0.97373333 | 0.00755667 |
| mAP50-95 (one class) | 0.82444470 | 0.82508099 | 0.81392539 | 0.82115036 | 0.00626509 |

## Budget 1422

| Metric | Seed 7 | Seed 13 | Seed 21 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| Plate-count accuracy | 0.89870000 | 0.92410000 | 0.92150000 | 0.91476667 | 0.01397474 |
| MAE (plates/image) | 0.11900000 | 0.09620000 | 0.09110000 | 0.10210000 | 0.01485631 |
| KCR | 0.96750000 | 0.97190000 | 0.96910000 | 0.96950000 | 0.00222711 |
| MPC | 0.01020000 | 0.01220000 | 0.01020000 | 0.01086667 | 0.00115470 |
| Precision at IoU 0.50 | 0.92020000 | 0.93280000 | 0.93450000 | 0.92916667 | 0.00781174 |
| Recall at IoU 0.50 | 0.98570000 | 0.98980000 | 0.98780000 | 0.98776667 | 0.00205020 |
| mAP50 (one class) | 0.98210000 | 0.98630000 | 0.98520000 | 0.98453333 | 0.00217792 |
| mAP50-95 (one class) | 0.86028755 | 0.86287157 | 0.86081644 | 0.86132519 | 0.00136507 |

## Variability check

Budgets with non-zero cross-seed SD in at least one metric: [50, 200, 400, 1422].
Individual zero-SD cells: none.
A zero-SD baseline is expected because it is not trained. Individual rate metrics can also tie; they are reported without alteration.

## Sources

Each seed directory contains prepared_manifest.json; derived AP calculations are in evaluation/nNNNN/seed_sweep_metrics.json and their test annotations in aggregate/seed_sweep_test_manifest.json.

- Seed 7, budget 0: [metrics](uc3m_yolo_finetuning/results_seed07/evaluation/n0000/yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json), [detections](uc3m_yolo_finetuning/results_seed07/evaluation/n0000/yolo/morsetechlab_yolo11x/raw_results.json).
- Seed 7, budget 50: [metrics](uc3m_yolo_finetuning/results_seed07/evaluation/n0050/yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json), [detections](uc3m_yolo_finetuning/results_seed07/evaluation/n0050/yolo/morsetechlab_yolo11x/raw_results.json).
- Seed 7, budget 200: [metrics](uc3m_yolo_finetuning/results_seed07/evaluation/n0200/yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json), [detections](uc3m_yolo_finetuning/results_seed07/evaluation/n0200/yolo/morsetechlab_yolo11x/raw_results.json).
- Seed 7, budget 400: [metrics](uc3m_yolo_finetuning/results_seed07/evaluation/n0400/yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json), [detections](uc3m_yolo_finetuning/results_seed07/evaluation/n0400/yolo/morsetechlab_yolo11x/raw_results.json).
- Seed 7, budget 1422: [metrics](uc3m_yolo_finetuning/results_seed07/evaluation/n1422/yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json), [detections](uc3m_yolo_finetuning/results_seed07/evaluation/n1422/yolo/morsetechlab_yolo11x/raw_results.json).
- Seed 13, budget 0: [metrics](uc3m_yolo_finetuning/results_seed13/evaluation/n0000/yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json), [detections](uc3m_yolo_finetuning/results_seed13/evaluation/n0000/yolo/morsetechlab_yolo11x/raw_results.json).
- Seed 13, budget 50: [metrics](uc3m_yolo_finetuning/results_seed13/evaluation/n0050/yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json), [detections](uc3m_yolo_finetuning/results_seed13/evaluation/n0050/yolo/morsetechlab_yolo11x/raw_results.json).
- Seed 13, budget 200: [metrics](uc3m_yolo_finetuning/results_seed13/evaluation/n0200/yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json), [detections](uc3m_yolo_finetuning/results_seed13/evaluation/n0200/yolo/morsetechlab_yolo11x/raw_results.json).
- Seed 13, budget 400: [metrics](uc3m_yolo_finetuning/results_seed13/evaluation/n0400/yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json), [detections](uc3m_yolo_finetuning/results_seed13/evaluation/n0400/yolo/morsetechlab_yolo11x/raw_results.json).
- Seed 13, budget 1422: [metrics](uc3m_yolo_finetuning/results_seed13/evaluation/n1422/yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json), [detections](uc3m_yolo_finetuning/results_seed13/evaluation/n1422/yolo/morsetechlab_yolo11x/raw_results.json).
- Seed 21, budget 0: [metrics](uc3m_yolo_finetuning/results_seed21/evaluation/n0000/yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json), [detections](uc3m_yolo_finetuning/results_seed21/evaluation/n0000/yolo/morsetechlab_yolo11x/raw_results.json).
- Seed 21, budget 50: [metrics](uc3m_yolo_finetuning/results_seed21/evaluation/n0050/yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json), [detections](uc3m_yolo_finetuning/results_seed21/evaluation/n0050/yolo/morsetechlab_yolo11x/raw_results.json).
- Seed 21, budget 200: [metrics](uc3m_yolo_finetuning/results_seed21/evaluation/n0200/yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json), [detections](uc3m_yolo_finetuning/results_seed21/evaluation/n0200/yolo/morsetechlab_yolo11x/raw_results.json).
- Seed 21, budget 400: [metrics](uc3m_yolo_finetuning/results_seed21/evaluation/n0400/yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json), [detections](uc3m_yolo_finetuning/results_seed21/evaluation/n0400/yolo/morsetechlab_yolo11x/raw_results.json).
- Seed 21, budget 1422: [metrics](uc3m_yolo_finetuning/results_seed21/evaluation/n1422/yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json), [detections](uc3m_yolo_finetuning/results_seed21/evaluation/n1422/yolo/morsetechlab_yolo11x/raw_results.json).
