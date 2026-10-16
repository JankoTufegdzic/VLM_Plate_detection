# Corrected SLP numbers after the count-annotation fix

Two filenames encoded one registration as two plates (`BG2407_ON` = BG 2407 ON;
`BG186CZ_BG2128LO_BG2583_CU` = BG 2583 CU). Both are now corrected. Metrics were
recomputed from the stored per-image predictions of all ten repeats — no model was
re-run, because every prediction is already on disk.

**Validation gate:** recomputing with the *uncorrected* ground truth reproduces every
published value in Table 2 and in the Results text exactly, to the last decimal. The
corrected values below therefore differ only because of the annotation fix.

## Dataset composition

| Quantity | Published | Corrected |
|---|---|---|
| Visible plates | 645 | **643** |
| Readable plates | 446 | **444** |
| Unreadable plates | 199 | 199 |
| Distinct registration strings | 285 | **283** |
| Images with >=1 readable plate | 350 | 350 |
| No-plate images | 10 | 10 |
| Single-plate images | 260 | **261** |
| Multi-plate images | 140 | **139** |

## Table 2 — Serbian data/serbian (means over 10 repeats)

| Approach | Strict | EM | CER | RR | CA |
|---|---|---|---|---|---|
| YOLO11x + FastPlateOCR | 49.02 → **49.27** | 57.71 → **58.00** | 15.49 → **15.21** | 61.43 → **62.16** | 71.71 → **72.20** |
| Qwen3-VL 8B Instruct | 40.12 → **40.22** | 40.31 → **40.43** | 17.51 → **17.24** | 43.97 → **44.41** | 79.34 → **79.83** |
| Qwen3.5 | 32.85 → **32.93** | 33.60 → **33.71** | 24.38 → **24.13** | 35.54 → **35.88** | 74.36 → **74.73** |
| Ministral 3 14B | 26.17 → **26.17** | 26.71 → **27.00** | 40.27 → **40.01** | 27.42 → **27.77** | 65.10 → **64.85** |
| Gemma 3 4B | 25.90 → **26.12** | 31.29 → **31.54** | 31.91 → **31.64** | 28.92 → **29.25** | 50.78 → **51.27** |
| MiniCPM-V 8B | 16.12 → **16.25** | 20.34 → **20.63** | 38.62 → **38.38** | 19.46 → **19.80** | 43.41 → **43.68** |
| GLM-OCR | 12.44 → **12.44** | 10.29 → **10.29** | 56.25 → **56.13** | 11.88 → **11.94** | 28.78 → **29.02** |
| YOLO11x + PaddleOCR | 12.44 → **12.44** | 7.43 → **7.43** | 51.16 → **50.92** | 8.97 → **9.01** | 71.71 → **72.20** |
| YOLO11x + Tesseract 5 | 8.05 → **8.05** | 0.57 → **0.57** | 90.19 → **90.04** | 0.45 → **0.45** | 71.71 → **72.20** |
| YOLO11x + EasyOCR | 7.56 → **7.56** | 0.00 → **0.00** | 91.78 → **91.71** | 0.00 → **0.00** | 71.71 → **72.20** |

Inference times are unaffected. **No ranking changes on any metric.**

## Derived statistics quoted in the Results text

| Statistic | Published | Corrected |
|---|---|---|
| Strict gap, YOLO-FastPlateOCR over Qwen3-VL | 8.90 pp | **9.05 pp** |
| EM gap, same pair | 17.40 pp | **17.57 pp** |
| CER gap, same pair | 2.02 pp | **2.03 pp** |
| CA gap, Qwen3-VL over YOLO | 7.63 pp | 7.63 pp |
| CA on single-plate images (Qwen3-VL / YOLO) | 96.65 / 82.69 | **96.66 / 82.76** |
| CA on multi-plate images (Qwen3-VL / YOLO) | 48.07 / 50.00 | **49.14 / 51.08** |
| EM on readable single-plate (YOLO / Qwen3-VL) | 70.82 / 50.69 | **70.94 / 50.55** |
| EM on readable multi-plate (YOLO / Qwen3-VL) | 31.62 / 19.66 | **31.90 / 20.00** |
| Strict on all multi-plate (YOLO / Qwen3-VL) | 20.71 / 13.93 | **20.86 / 14.17** |
| Shared CA of the four YOLO pipelines | 71.71 | **72.20** |
| Ministral 3 aggregate predicted plates | ~645 | ~645 (ground truth now 643) |
| YOLO11x clean on no-plate images | 9 of 10 | 9 of 10 (unchanged) |

Unaffected: Table 3 (OpenALPR-EU, UC3M-LP), the whole annotation-budget study, and all
inference-time and speed-ratio claims.

## Reproducing this

`data/serbian/name_history.json` maps current filenames to the names used inside the stored
results/vlm/baseline, covering both the collision-breaking renames and these two count corrections.
Any re-evaluation against the stored raw results/vlm/baseline must go through it.
