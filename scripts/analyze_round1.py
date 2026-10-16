#!/usr/bin/env python3
"""Round-1 revision analysis over the 435-image Table 2 campaign.

Computes everything needed for reviewer comments 1.3, 1.5, 2.7 and for refreshing the
derived statistics quoted in Section 4.1. Reads only stored predictions - no model is run.

usage:
    python scripts/analyze_round1.py                       > analysis_round1.txt
    python scripts/analyze_round1.py --runs <dir>          > analysis_round1.txt
"""
from __future__ import annotations

# Support direct execution from the repository root: python scripts/<name>.py
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402
from src.utils import ground_truth_from_filenames, parse_plate_sequence  # noqa: E402
from src.evaluator import evaluate  # noqa: E402

YOLO_OCR = "yolo_ocr/fastplateocr_cct_s_v2_global/raw_results.json"
YOLO_DET = "yolo/morsetechlab_yolo11x/raw_results.json"
VLM = "vlm/raw_results.json"
HEADLINE = "MorseTechLab YOLO11x License Plate + FastPlateOCR cct-s-v2-global-model"
QWEN = "qwen3-vl:8b-instruct [one stage]"


def pct(a, b):
    return 100.0 * a / b if b else float("nan")


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / 'results/repeated/table2_435' / "runs")
    args = ap.parse_args()

    repeats = sorted(p for p in args.runs.glob("repeat_*") if p.is_dir())
    if not repeats:
        print(f"ERROR: no repeat_* folders under {args.runs}")
        return 1

    images = sorted(
        p for p in (ROOT / "data/serbian" / "images").iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    gt = ground_truth_from_filenames({p.name for p in images}, "_")
    counts = {name: parse_plate_sequence(text)[1] for name, text in gt.items()}
    readable = {name: parse_plate_sequence(text)[0] for name, text in gt.items()}

    single = {n for n, c in counts.items() if c == 1}
    multi = {n for n, c in counts.items() if c >= 2}
    negatives = {n for n, c in counts.items() if c == 0}

    print("=" * 78)
    print("PART 0  dataset as evaluated")
    print("=" * 78)
    print(f"images {len(images)} | plates {sum(counts.values())} | "
          f"readable {sum(len(v) for v in readable.values())}")
    print(f"no-plate {len(negatives)} | single-plate {len(single)} | multi-plate {len(multi)}")
    print(f"repeats found: {len(repeats)}")

    # ---------------------------------------------------------------- PART 1
    print()
    print("=" * 78)
    print("PART 1  per-model statistics over the whole set and by scene type")
    print("=" * 78)

    def subset_metrics(files, keep):
        """Mean metrics per model over the images in *keep*, across all repeats."""
        acc = collections.defaultdict(list)
        for repeat in repeats:
            rows = []
            for rel in files:
                path = repeat / "table2" / rel
                if path.is_file():
                    rows += json.load(open(path, encoding="utf-8"))
            rows = [r for r in rows if r["filename"] in keep]
            if not rows:
                continue
            for model, m in evaluate(rows, {k: gt[k] for k in keep}).items():
                acc[model].append(m)
        return acc

    allfiles = [VLM, YOLO_OCR]
    for label, keep in (("ALL", set(gt)), ("SINGLE-PLATE", single),
                        ("MULTI-PLATE", multi), ("NO-PLATE", negatives)):
        acc = subset_metrics(allfiles, keep)
        print(f"\n--- {label}  ({len(keep)} images)")
        print(f'{"model":<58}{"Strict":>8}{"EM":>8}{"CER":>8}{"RR":>8}{"CA":>8}')
        for model in sorted(acc):
            if "[two stage" in model:
                continue
            v = acc[model]

            def mean(key):
                vals = [x[key] for x in v if x.get(key) is not None]
                return statistics.mean(vals) * 100 if vals else float("nan")

            print(f"{model[:56]:<58}{mean('good_output_rate'):>8.2f}{mean('exact_match'):>8.2f}"
                  f"{mean('mean_cer'):>8.2f}{mean('readable_plate_recall'):>8.2f}"
                  f"{mean('plate_count_accuracy'):>8.2f}")

    # ---------------------------------------------------------------- PART 2
    print()
    print("=" * 78)
    print("PART 2  over-counting, and behaviour on the negatives (comment 1.5)")
    print("=" * 78)
    over = collections.defaultdict(list)
    hallucinated = collections.defaultdict(list)
    predicted_total = collections.defaultdict(list)
    for repeat in repeats:
        rows = []
        for rel in allfiles:
            path = repeat / "table2" / rel
            if path.is_file():
                rows += json.load(open(path, encoding="utf-8"))
        by_model = collections.defaultdict(dict)
        for r in rows:
            by_model[r.get("model", "?")][r["filename"]] = r
        for model, d in by_model.items():
            if "two stage" in str(model).lower():
                continue
            o = t = h = tot = 0
            for name, expected in counts.items():
                if name not in d:
                    continue
                p = parse_plate_sequence(d[name].get("predicted") or "")[1]
                t += 1
                tot += p
                if p > expected:
                    o += 1
                if name in negatives and p > 0:
                    h += 1
            if t:
                over[model].append(pct(o, t))
                hallucinated[model].append(h)
                predicted_total[model].append(tot)
    print(f'{"model":<58}{"over-count %":>14}{"neg. with a plate":>19}{"plates predicted":>18}')
    for model in sorted(over):
        print(f"{model[:56]:<58}{statistics.mean(over[model]):>14.2f}"
              f"{statistics.mean(hallucinated[model]):>13.1f} / {len(negatives):<3}"
              f"{statistics.mean(predicted_total[model]):>18.0f}")

    # ---------------------------------------------------------------- PART 3
    print()
    print("=" * 78)
    print("PART 3  IoU-verified error typology (comments 1.3 and 2.7)")
    print("=" * 78)
    subset = json.load(open(ROOT / "data/serbian" / "localization_subset.json", encoding="utf-8"))
    excluded = {e["image"] for e in subset["excluded"]}
    evaluable = [p for p in images if p.name not in excluded]

    boxes = {}
    for p in evaluable:
        w, h = Image.open(p).size
        rows = []
        for line in (ROOT / "data/serbian" / "labels" / f"{p.stem}.txt").read_text().splitlines():
            if not line.strip():
                continue
            _, x, y, bw, bh = (float(v) for v in line.split())
            rows.append(((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h))
        boxes[p.name] = rows

    for scope_name, scope in (("localisation subset", set(boxes)),
                              ("multi-plate images only", set(boxes) & multi)):
        det_path = repeats[0] / "table2" / YOLO_DET
        ocr_path = repeats[0] / "table2" / YOLO_OCR
        if not det_path.is_file():
            print(f"  missing {det_path}")
            break
        det = {r["filename"]: r for r in json.load(open(det_path, encoding="utf-8"))}
        ocr = {r["filename"]: r for r in json.load(open(ocr_path, encoding="utf-8"))}
        tp = fp = fn = 0
        text_ok = text_bad = 0
        for name in sorted(scope):
            gtb = boxes.get(name, [])
            d = det.get(name)
            if d is None:
                continue
            pred = [b["xyxy"] for b in d.get("detections", [])]
            used = set()
            for b in pred:
                best, bi = 0.0, None
                for i, g in enumerate(gtb):
                    if i in used:
                        continue
                    v = iou(b, g)
                    if v > best:
                        best, bi = v, i
                if best >= 0.5:
                    used.add(bi)
                    tp += 1
                else:
                    fp += 1
            fn += len(gtb) - len(used)
            exp = readable.get(name, [])
            if exp:
                got = parse_plate_sequence(ocr.get(name, {}).get("predicted") or "")[0]
                remaining = list(got)
                for plate in exp:
                    if plate in remaining:
                        remaining.remove(plate)
                        text_ok += 1
                    else:
                        text_bad += 1
        print(f"\n--- {scope_name}: {len(scope)} images, {sum(len(boxes.get(n, [])) for n in scope)} boxes")
        print(f"    localisation  TP {tp} | FP {fp} | FN {fn} | "
              f"precision {pct(tp, tp + fp):.2f}% | recall {pct(tp, tp + fn):.2f}%")
        print(f"    readable plates: correctly transcribed {text_ok} | wrong or missing {text_bad} "
              f"({pct(text_ok, text_ok + text_bad):.2f}% correct)")
        print("    note: localisation from repeat_01 (the detector is deterministic)")

    # ---------------------------------------------------------------- PART 4
    print()
    print("=" * 78)
    print("PART 4  multi-plate failure modes for the VLM (comment 2.7)")
    print("=" * 78)
    cat = collections.defaultdict(collections.Counter)
    for repeat in repeats:
        path = repeat / "table2" / VLM
        if not path.is_file():
            continue
        for r in json.load(open(path, encoding="utf-8")):
            model = r.get("model", "?")
            if "two stage" in str(model).lower() or r["filename"] not in multi:
                continue
            name = r["filename"]
            expected_count = counts[name]
            got_plates, got_count = parse_plate_sequence(r.get("predicted") or "")
            exp_text = list(readable[name])
            matched = 0
            remaining = list(got_plates)
            for plate in exp_text:
                if plate in remaining:
                    remaining.remove(plate)
                    matched += 1
            if r.get("error"):
                cat[model]["malformed output"] += 1
            elif got_count < expected_count:
                cat[model]["missed plates (under-count)"] += 1
            elif got_count > expected_count:
                cat[model]["hallucinated plates (over-count)"] += 1
            elif matched < len(exp_text):
                cat[model]["right count, wrong text"] += 1
            else:
                cat[model]["fully correct"] += 1
    order = ["fully correct", "right count, wrong text", "missed plates (under-count)",
             "hallucinated plates (over-count)", "malformed output"]
    print(f'{"model":<30}' + "".join(f"{k[:24]:>26}" for k in order))
    for model in sorted(cat):
        total = sum(cat[model].values())
        print(f"{model[:28]:<30}" + "".join(f"{pct(cat[model][k], total):>25.2f}%" for k in order))
    print(f"\n(percentages of {len(multi)} multi-plate images, averaged over {len(repeats)} repeats)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
