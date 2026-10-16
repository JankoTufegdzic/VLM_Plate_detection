"""Summarise completed seeds; derive test AP50--95 from saved detections only."""
from __future__ import annotations

# Support direct execution from the repository root: python scripts/<name>.py
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import hashlib
import json
import re
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from src.external_evaluator import _average_precision, _iou, _localization_metrics
from uc3m_yolo_finetuning.checkpoint_retention import results_retained

ROOT = Path(__file__).resolve().parents[1]
UC3M = ROOT / "uc3m_yolo_finetuning"
SEEDS = (7, 13, 21)
BUDGETS = (0, 50, 200, 400, 1422)
METRICS = {
    "plate_count_accuracy": "Plate-count accuracy",
    "mean_plate_count_error": "MAE (plates/image)",
    "known_character_recall": "KCR",
    "masked_pattern_compatible_rate": "MPC",
    "localization_precision_iou50": "Precision at IoU 0.50",
    "localization_recall_iou50": "Recall at IoU 0.50",
    "localization_ap50": "mAP50 (one class)",
    "localization_ap50_95": "mAP50-95 (one class)",
}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def ap_at_threshold(rows, records, threshold: float) -> float:
    boxes = {name: [plate["bbox_xyxy"] for plate in record.get("plates", [])]
             for name, record in records.items()}
    predictions = []
    for row in rows:
        if row.get("error"):
            raise ValueError(f"Inference error in {row['filename']}")
        for detection in row.get("detections", []):
            box = detection.get("xyxy")
            if isinstance(box, list) and len(box) == 4:
                predictions.append((float(detection.get("confidence") or 0), row["filename"], box))
    predictions.sort(key=lambda item: item[0], reverse=True)
    matched = defaultdict(set)
    tp, fp = [], []
    for _, filename, box in predictions:
        candidates = [(index, _iou(box, expected))
                      for index, expected in enumerate(boxes.get(filename, []))
                      if index not in matched[filename]]
        index, overlap = max(candidates, key=lambda item: item[1]) if candidates else (-1, 0.0)
        hit = index >= 0 and overlap >= threshold
        if hit:
            matched[filename].add(index)
        tp.append(int(hit))
        fp.append(int(not hit))
    value = _average_precision(tp, fp, sum(map(len, boxes.values())))
    if value is None:
        raise ValueError("No ground-truth boxes for AP calculation")
    return value


def main() -> None:
    ledger = read(ROOT / 'results/runtime/seed_sweep_status.json')
    if not set(SEEDS).issubset(ledger["completed_seeds"]):
        raise RuntimeError("All three seeds must finish before aggregation")
    test_manifest = read(UC3M / "prepared/test_manifest.json")
    records = {row["filename"]: row for row in test_manifest["records"]}
    thresholds = [value / 100 for value in range(50, 100, 5)]
    per_seed = {}
    sources = []
    snapshots = {}
    statuses = {}
    log_audits = {}
    for seed in SEEDS:
        base = UC3M / f"results_seed{seed:02d}"
        status = read(base / "experiment_status.json")
        statuses[seed] = status
        log_lines = re.sub(r"\x1b\[[0-9;]*m", "", (base / "experiment.log").read_text(encoding="utf-8", errors="replace")).splitlines()
        audit = {"download_retry_lines": sum("Download failure, retrying" in line for line in log_lines),
                 "amp_checks_skipped": sum("AMP: checks skipped" in line for line in log_lines),
                 "matching_log_lines": [line for line in log_lines if "Download failure, retrying" in line or "AMP: checks skipped" in line],
                 "source": str((base / "experiment.log").relative_to(ROOT))}
        log_audits[seed] = audit
        (base / "aggregate/seed_sweep_log_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        assert status["status"] == "complete"
        assert set(BUDGETS[1:]).issubset(status["completed_sizes"])
        snapshot = read(base / "prepared_manifest.json")
        snapshots[seed] = snapshot
        assert snapshot["seed"] == seed
        assert {f"{name}.jpg" for name in snapshot["test_ids"]} == set(records)
        for name in snapshot["test_ids"]:
            annotation = Path(snapshot["source_root"]) / "test" / f"{name}.json"
            actual = hashlib.sha256(annotation.read_bytes()).hexdigest()
            assert actual == snapshot["records"][f"test/{name}"]["source_annotation_sha256"]
        per_seed[seed] = {}
        for budget in BUDGETS:
            evaluation = base / "evaluation" / f"n{budget:04d}"
            summary_path = evaluation / "yolo_ocr/fastplateocr_cct_s_v2_global/external_evaluation/external_validation_summary.json"
            summary = read(summary_path)[0]
            assert summary["n_errors"] == 0 and summary["n_images"] == len(records)
            if budget:
                completion = read(base / "training" / f"n{budget:04d}" / "training_complete.json")
                assert completion["seed"] == seed and completion["size"] == budget
                assert Path(completion["best_checkpoint"]).is_file() or results_retained(base, budget)
            detection_path = evaluation / "yolo/morsetechlab_yolo11x/raw_results.json"
            detections = read(detection_path)
            assert len(detections) == len(records)
            assert {row["filename"] for row in detections} == set(records)
            native = _localization_metrics(detections, records)
            aps = [ap_at_threshold(detections, records, threshold) for threshold in thresholds]
            assert round(aps[0], 4) == native["localization_ap50"] == summary["localization_ap50"]
            for key in ("localization_precision_iou50", "localization_recall_iou50"):
                assert native[key] == summary[key]
            metrics = {key: summary[key] for key in METRICS if key != "localization_ap50_95"}
            metrics["localization_ap50_95"] = statistics.mean(aps)
            per_seed[seed][budget] = metrics
            sources.append((seed, budget, summary_path.relative_to(ROOT).as_posix(), detection_path.relative_to(ROOT).as_posix()))
            derived = {"metrics": metrics, "iou_thresholds": thresholds, "ap_by_threshold": aps,
                       "summary_source": str(summary_path.relative_to(ROOT)),
                       "detection_source": str(detection_path.relative_to(ROOT)),
                       "note": "Integral precision-envelope AP from retained detections; confidence 0.25, NMS IoU 0.45. One plate class. No new inference."}
            (evaluation / "seed_sweep_metrics.json").write_text(json.dumps(derived, indent=2), encoding="utf-8")
        (base / "aggregate/seed_sweep_test_manifest.json").write_text(json.dumps(test_manifest, indent=2), encoding="utf-8")
    for index, left in enumerate(SEEDS):
        for right in SEEDS[index + 1:]:
            for budget in BUDGETS[1:]:
                assert set(snapshots[left]["nested_training_order"][:budget]) != set(snapshots[right]["nested_training_order"][:budget])
    start = min(datetime.fromisoformat(s["started_at_utc"]) for s in statuses.values())
    finish = max(datetime.fromisoformat(s["updated_at_utc"]) for s in statuses.values())
    elapsed = finish - start
    lines = ["# UC3M-LP multi-seed budget study", "",
             f"Experiment wall-clock duration: {elapsed} (UTC {start.isoformat()} to {finish.isoformat()}, including the checkpoint-policy restart). Sources: each seed's experiment_status.json.",
             "All three seeds completed all four training budgets and the baseline. All 15 evaluations contain 395 test images and zero reported inference errors.",
             f"Logs contain {sum(a['download_retry_lines'] for a in log_audits.values())} download-retry messages for the auxiliary YOLO26n AMP-check model and {sum(a['amp_checks_skipped'] for a in log_audits.values())} skipped AMP checks. Training continued with amp=True; these were not inference failures. Per-seed counts and original messages are preserved in aggregate/seed_sweep_log_audit.json.",
             "Three seeds (7, 13, 21); four training budgets (50, 200, 400, 1422) plus the original-checkpoint baseline (0).",
             "All rates are fractions on [0, 1]; MAE is plates/image. SD is sample SD (ddof=1), computed from the three stored per-seed values.",
             "Seed changes affect training-subset membership/order, the validation split, and optimisation. The official test set is identical across seeds.",
             "This covers three seeds, rather than the reviewer's example of five, and four of the eight published budgets. It is descriptive variability evidence, not a significance test of the crossover.",
             "Periodic epoch checkpoints were disabled during seed 7, budget 200, which resumed from a verified last.pt checkpoint. After the sweep, the user requested raw results only: all seed-sweep checkpoints, including best.pt, last.pt, periodic snapshots and evaluation hard links, were removed after verifying the raw results. Removal records and SHA-256 hashes are in each evaluation/nNNNN/checkpoints_removed.json. Future seed sweeps discard temporary weights after each verified evaluation.",
             "", "Localization uses the official test boxes and saved detections retained at confidence 0.25 (NMS IoU 0.45). AP50 reproduces the repository evaluator exactly. AP50-95 averages the same integral precision-envelope AP over IoU 0.50:0.05:0.95; these are not the training-validation metrics or a separate low-confidence COCO evaluation.", ""]
    variable_budgets = []
    zero_cells = []
    for budget in BUDGETS:
        lines.extend([f"## Budget {budget}" + (" (baseline)" if budget == 0 else ""), "",
                      "| Metric | Seed 7 | Seed 13 | Seed 21 | Mean | Sample SD |",
                      "|---|---:|---:|---:|---:|---:|"])
        has_variation = False
        for key, label in METRICS.items():
            values = [float(per_seed[seed][budget][key]) for seed in SEEDS]
            sd = statistics.stdev(values)
            has_variation |= sd > 0
            if budget and sd == 0:
                zero_cells.append(f"budget {budget}: {label}")
            numbers = values + [statistics.mean(values), sd]
            lines.append(f"| {label} | " + " | ".join(f"{value:.8f}" for value in numbers) + " |")
        if budget and has_variation:
            variable_budgets.append(budget)
        lines.append("")
    lines += ["## Variability check", "", f"Budgets with non-zero cross-seed SD in at least one metric: {variable_budgets}.",
              "Individual zero-SD cells: " + ("; ".join(zero_cells) if zero_cells else "none") + ".",
              "A zero-SD baseline is expected because it is not trained. Individual rate metrics can also tie; they are reported without alteration.", "",
              "## Sources", "", "Each seed directory contains prepared_manifest.json; derived AP calculations are in evaluation/nNNNN/seed_sweep_metrics.json and their test annotations in aggregate/seed_sweep_test_manifest.json.", ""]
    for seed, budget, summary, detection in sources:
        lines.append(f"- Seed {seed}, budget {budget}: [metrics]({summary}), [detections]({detection}).")
    (ROOT / 'results/runtime/seed_sweep_summary.md').write_text("\n".join(lines) + "\n", encoding="utf-8")
    if set(variable_budgets) != set(BUDGETS[1:]):
        raise RuntimeError("At least one trained budget has zero SD for every metric; inspect the summary")
    print("Saved seed_sweep_summary.md; all trained budgets show cross-seed variation.")


if __name__ == "__main__":
    main()
