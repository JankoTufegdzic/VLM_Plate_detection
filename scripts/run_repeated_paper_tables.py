#!/usr/bin/env python3
"""Repeat inference for paper Tables 2 and 3 and aggregate Tables 2--5."""

from __future__ import annotations

# Support direct execution from the repository root: python scripts/<name>.py
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'results/repeated/paper_tables'
DEFAULT_TABLE2_OUTPUT = ROOT / 'results/repeated/table2'
DEFAULT_TABLE3_OUTPUT = ROOT / 'results/repeated/table3'
TABLE45_CSV = (
    ROOT
    / "uc3m_yolo_finetuning"
    / "repeated_detection_results"
    / "aggregate"
    / "detection_metrics_mean_sd.csv"
)
YOLO_MODEL = "MorseTechLab YOLO11x License Plate"
YOLO_SLUG = "morsetechlab_yolo11x"
FAST_OCR = "fastplateocr_cct_s_v2_global"
VLM_MODELS = [
    "qwen3-vl:8b-instruct",
    "qwen3.5:latest",
    "ministral-3:14b",
    "gemma3:4b",
    "minicpm-v:8b",
    "glm-ocr:latest",
]
VLM_LABELS = {
    "qwen3-vl:8b-instruct": "Qwen3-VL 8B Instruct",
    "qwen3.5:latest": "Qwen3.5",
    "ministral-3:14b": "Ministral 3 14B",
    "gemma3:4b": "Gemma 3 4B",
    "minicpm-v:8b": "MiniCPM-V 8B",
    "glm-ocr:latest": "GLM-OCR",
}
OCR_LABELS = {
    "fastplateocr_cct_s_v2_global": "YOLO11x + FastPlateOCR",
    "paddleocr_en_ppocrv5_mobile_rec": "YOLO11x + PaddleOCR",
    "tesseract5_lstm_eng_best": "YOLO11x + Tesseract 5",
    "easyocr_english": "YOLO11x + EasyOCR",
}
TABLE2_ORDER = [
    "YOLO11x + FastPlateOCR",
    *VLM_LABELS.values(),
    "YOLO11x + PaddleOCR",
    "YOLO11x + Tesseract 5",
    "YOLO11x + EasyOCR",
]
TABLE3_ORDER = ["YOLO11x + FastPlateOCR", *VLM_LABELS.values()]
TABLE2_METRICS = {
    "strict": ("Strict", 100.0, 2),
    "em": ("EM", 100.0, 2),
    "cer": ("CER", 100.0, 2),
    "rr": ("RR", 100.0, 2),
    "ca": ("CA", 100.0, 2),
    "time": ("Time (s)", 1.0, 3),
}
TABLE3_METRICS = {
    "eu_strict": ("EU Strict", 100.0, 2),
    "eu_em": ("EU EM", 100.0, 2),
    "eu_cer": ("EU CER", 100.0, 2),
    "eu_ca": ("EU CA", 100.0, 2),
    "uc_ca": ("UC CA", 100.0, 2),
    "uc_mae": ("UC MAE", 1.0, 4),
    "time_eu": ("Time EU (s)", 1.0, 3),
    "time_uc": ("Time UC (s)", 1.0, 3),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def save_yaml(value: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(value, allow_unicode=True, sort_keys=False, width=100),
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def append_log(path: Path, message: str) -> None:
    timestamped = f"[{utc_now()}] {message}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as handle:
        handle.write(timestamped)
    print(timestamped, end="", flush=True)


def run_command(command: list[str], log_path: Path, env: dict[str, str]) -> None:
    append_log(log_path, "RUN " + subprocess.list2cmdline(command))
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def vlm_error_counts(config_path: Path) -> tuple[int, int]:
    config = load_yaml(config_path)
    raw_path = Path(config["output"]["results_dir"]) / "raw_results.json"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Resumable VLM output is missing: {raw_path}")
    errors = [row for row in load_json(raw_path) if row.get("error")]
    return len(errors), sum(bool(row.get("fatal_error")) for row in errors)


def run_vlm_with_retries(
    command: list[str],
    log_path: Path,
    env: dict[str, str],
    max_passes: int,
) -> None:
    config_index = command.index("--config") + 1
    config_path = Path(command[config_index])
    for retry_pass in range(1, max_passes + 1):
        run_command(command, log_path, env)
        error_count, fatal_count = vlm_error_counts(config_path)
        if error_count == 0:
            if retry_pass > 1:
                append_log(
                    log_path,
                    f"VLM retries succeeded after {retry_pass} passes: {config_path}",
                )
            return
        append_log(
            log_path,
            f"VLM pass {retry_pass}/{max_passes} left {error_count} error(s), "
            f"including {fatal_count} fatal error(s); retrying only failed rows",
        )
    raise RuntimeError(
        f"VLM inference still has {error_count} error(s) after {max_passes} passes: "
        f"{config_path}"
    )


def run_workflow_command(
    command: list[str],
    log_path: Path,
    env: dict[str, str],
    vlm_retry_passes: int,
) -> None:
    if any(Path(part).name == "run_vlm_resumable.py" for part in command):
        run_vlm_with_retries(command, log_path, env, vlm_retry_passes)
    else:
        run_command(command, log_path, env)


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return value


def create_table2_configs(repeat_root: Path) -> dict[str, Path]:
    config_dir = repeat_root / "table2" / "generated_configs"
    vlm = load_yaml(ROOT / "configs/config.yaml")
    vlm["models"] = VLM_MODELS
    vlm.setdefault("inference", {})["methods"] = ["one_stage"]
    vlm["data"] = {
        "images_dir": str((ROOT / "data/serbian" / "images").resolve()),
        "filename_delimiter": "_",
        "max_images": None,
        "random_seed": 42,
    }
    vlm["output"] = {"results_dir": str((repeat_root / "table2" / "vlm").resolve())}
    vlm_path = config_dir / "vlm.yaml"
    save_yaml(vlm, vlm_path)

    yolo = load_yaml(ROOT / "configs/yolo_config.yaml")
    yolo["data"] = {
        "images_dir": str((ROOT / "data/serbian" / "images").resolve()),
        "filename_delimiter": "_",
        "max_images": None,
        "random_seed": 42,
    }
    yolo["output"].update(
        {
            "results_dir": str((repeat_root / "table2" / "yolo").resolve()),
            "weights_cache_dir": str((ROOT / 'results/yolo').resolve()),
            "save_annotated_images": False,
        }
    )
    yolo_path = config_dir / "yolo.yaml"
    save_yaml(yolo, yolo_path)

    ocr = load_yaml(ROOT / "configs/yolo_ocr_config.yaml")
    ocr["data"] = {
        "images_dir": str((ROOT / "data/serbian" / "images").resolve()),
        "filename_delimiter": "_",
        "yolo_results_json": str(
            (repeat_root / "table2" / "yolo" / YOLO_SLUG / "raw_results.json").resolve()
        ),
        "detector_name": YOLO_MODEL,
    }
    ocr["output"].update(
        {
            "results_dir": str((repeat_root / "table2" / "yolo_ocr").resolve()),
            "model_assets_dir": str(
                (ROOT / 'results/yolo' / YOLO_SLUG / "ocr_results" / "model_assets").resolve()
            ),
            "save_annotated_images": False,
            "save_crop_contact_sheets": False,
            "vlm_summary_path": str(
                (repeat_root / "table2" / "vlm" / "evaluation_summary.json").resolve()
            ),
        }
    )
    ocr_path = config_dir / "ocr.yaml"
    save_yaml(ocr, ocr_path)
    return {"vlm": vlm_path, "yolo": yolo_path, "ocr": ocr_path}


def table2_commands(configs: dict[str, Path]) -> list[list[str]]:
    python = str(Path(sys.executable).resolve())
    return [
        [
            python,
            "-u",
            str(ROOT / "scripts/external" / "run_vlm_resumable.py"),
            "--config",
            str(configs["vlm"]),
            "--retry-errors",
        ],
        [
            python,
            "-u",
            str(ROOT / "scripts" / "run_yolo_analysis.py"),
            "--config",
            str(configs["yolo"]),
            "--model",
            YOLO_MODEL,
            "--skip-annotated-images",
        ],
        [
            python,
            "-u",
            str(ROOT / "scripts" / "run_yolo_ocr_analysis.py"),
            "--config",
            str(configs["ocr"]),
            "--skip-annotated-images",
            "--skip-contact-sheets",
        ],
    ]


def table3_commands(repeat_root: Path) -> list[list[str]]:
    python = str(Path(sys.executable).resolve())
    table3_root = repeat_root / "table3"
    base = [
        python,
        "-u",
        str(ROOT / "scripts/external" / "run_all.py"),
        "--output-root",
        str(table3_root),
        "--vlm-method",
        "one_stage",
    ]
    commands = [[*base]]
    for dataset in ("openalpr_eu", "uc3m_lp"):
        commands.append(
            [
                python,
                "-u",
                str(ROOT / "scripts/external" / "run_vlm_resumable.py"),
                "--config",
                str(table3_root / dataset / "generated_configs" / "vlm.yaml"),
                "--retry-errors",
            ]
        )
    commands.append([*base, "--steps", "compare"])
    return commands


def identify_vlm(value: str) -> str | None:
    for model, label in VLM_LABELS.items():
        if model in value and "one stage" in value.lower():
            return label
    return None


def ensure_no_errors(row: dict[str, Any], context: str) -> None:
    if int(row.get("n_errors") or 0) != 0:
        raise RuntimeError(f"{context} has {row['n_errors']} inference error(s)")


def extract_table2(repeat_root: Path, repeat: int) -> list[dict[str, Any]]:
    summary_path = repeat_root / "table2" / "vlm" / "evaluation_summary.json"
    ocr_path = repeat_root / "table2" / "yolo_ocr" / "model_comparison.json"
    if not summary_path.is_file() or not ocr_path.is_file():
        raise FileNotFoundError("Table 2 summaries are incomplete")
    summary = load_json(summary_path)
    rows: list[dict[str, Any]] = []
    for approach, metrics in summary.items():
        label = identify_vlm(approach)
        if label is None:
            continue
        ensure_no_errors(metrics, f"Table 2 {label}")
        rows.append(
            {
                "repeat": repeat,
                "approach": label,
                "strict": metrics["good_output_rate"],
                "em": metrics["exact_match"],
                "cer": metrics["mean_cer"],
                "rr": metrics["readable_plate_recall"],
                "ca": metrics["plate_count_accuracy"],
                "time": metrics["mean_elapsed_seconds"],
            }
        )
    for metrics in load_json(ocr_path):
        backend = metrics.get("ocr_backend_id")
        label = OCR_LABELS.get(str(backend))
        if label is None:
            continue
        ensure_no_errors(metrics, f"Table 2 {label}")
        rows.append(
            {
                "repeat": repeat,
                "approach": label,
                "strict": metrics["good_output_rate"],
                "em": metrics["exact_match"],
                "cer": metrics["mean_cer"],
                "rr": metrics["readable_plate_recall"],
                "ca": metrics["plate_count_accuracy"],
                "time": metrics["mean_elapsed_seconds"],
            }
        )
    found = {row["approach"] for row in rows}
    if found != set(TABLE2_ORDER):
        raise RuntimeError(f"Table 2 approaches mismatch: found {sorted(found)}")
    return sorted(rows, key=lambda row: TABLE2_ORDER.index(row["approach"]))


def external_rows(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    output: dict[str, dict[str, Any]] = {}
    for row in load_json(path):
        if row.get("pipeline") == "YOLO11x + OCR":
            output["YOLO11x + FastPlateOCR"] = row
            continue
        label = identify_vlm(str(row.get("model") or ""))
        if label:
            output[label] = row
    if set(output) != set(TABLE3_ORDER):
        raise RuntimeError(f"Table 3 approaches mismatch in {path}: {sorted(output)}")
    return output


def extract_table3(repeat_root: Path, repeat: int) -> list[dict[str, Any]]:
    eu = external_rows(
        repeat_root / "table3" / "openalpr_eu" / "comparison" / "external_validation_summary.json"
    )
    uc = external_rows(
        repeat_root / "table3" / "uc3m_lp" / "comparison" / "external_validation_summary.json"
    )
    rows: list[dict[str, Any]] = []
    for label in TABLE3_ORDER:
        eu_row = eu[label]
        uc_row = uc[label]
        ensure_no_errors(eu_row, f"Table 3 EU {label}")
        ensure_no_errors(uc_row, f"Table 3 UC {label}")
        rows.append(
            {
                "repeat": repeat,
                "approach": label,
                "eu_strict": eu_row["good_output_rate"],
                "eu_em": eu_row["exact_match"],
                "eu_cer": eu_row["mean_cer"],
                "eu_ca": eu_row["plate_count_accuracy"],
                "uc_ca": uc_row["plate_count_accuracy"],
                "uc_mae": uc_row["mean_plate_count_error"],
                "time_eu": eu_row["mean_elapsed_seconds"],
                "time_uc": uc_row["mean_elapsed_seconds"],
            }
        )
    return rows


def format_mean_sd(values: list[float], scale: float, digits: int) -> tuple[float, float | None, str]:
    scaled = [value * scale for value in values]
    mean = statistics.fmean(scaled)
    sd = statistics.stdev(scaled) if len(scaled) >= 2 else None
    text = (
        f"{mean:.{digits}f} ± {sd:.{digits}f}"
        if sd is not None
        else f"{mean:.{digits}f} ± N/A"
    )
    return mean, sd, text


def summarize(
    raw_rows: list[dict[str, Any]],
    order: list[str],
    metric_config: dict[str, tuple[str, float, int]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    numeric_rows: list[dict[str, Any]] = []
    paper_rows: list[dict[str, Any]] = []
    for approach in order:
        group = [row for row in raw_rows if row["approach"] == approach]
        if not group:
            continue
        numeric: dict[str, Any] = {"approach": approach, "completed_repeats": len(group)}
        paper: dict[str, Any] = {"Approach": approach, "Completed repeats": len(group)}
        for metric, (label, scale, digits) in metric_config.items():
            values = [float(row[metric]) for row in group if row.get(metric) is not None]
            if not values:
                mean = sd = None
                text = "N/A"
            else:
                mean, sd, text = format_mean_sd(values, scale, digits)
            numeric[f"{metric}_n"] = len(values)
            numeric[f"{metric}_mean"] = mean
            numeric[f"{metric}_sample_sd"] = sd
            numeric[f"{metric}_mean_pm_sd"] = text
            paper[label] = text
        if metric_config is TABLE3_METRICS:
            paper["Time EU/UC"] = f"{paper.pop('Time EU (s)')} / {paper.pop('Time UC (s)')}"
        numeric_rows.append(numeric)
        paper_rows.append(paper)
    return numeric_rows, paper_rows


def completed_table_rows(
    output_root: Path, repeats: int, table: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    extractor = extract_table2 if table == 2 else extract_table3
    for repeat in range(1, repeats + 1):
        repeat_root = output_root / "runs" / f"repeat_{repeat:02d}"
        if not (repeat_root / f"table{table}_complete.json").is_file():
            continue
        rows.extend(extractor(repeat_root, repeat))
    return rows


def table45_rows(
    source_path: Path = TABLE45_CSV,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source = read_csv(source_path)
    table4: list[dict[str, Any]] = []
    table5: list[dict[str, Any]] = []
    for row in source:
        table4.append(
            {
                "Training images": row["Training images"],
                "Annotated plates": row["Annotated plates"],
                "Completed repeats": row["Completed repeats"],
                "CA (%)": row["CA (%)"],
                "MAE": row["MAE"],
                "KCR (%)": row["KCR (%)"],
                "MPC (%)": row["MPC (%)"],
            }
        )
        table5.append(
            {
                "Training images": row["Training images"],
                "Completed repeats": row["Completed repeats"],
                "Precision@0.50 (%)": row["Precision@0.50 (%)"],
                "Recall@0.50 (%)": row["Recall@0.50 (%)"],
                "F1@0.50 (%)": row["F1@0.50 (%)"],
                "AP50 (%)": row["AP50 (%)"],
                "Mean matched IoU (%)": row["Mean matched IoU (%)"],
            }
        )
    return table4, table5


def write_workbook(path: Path, sheets: list[tuple[str, list[dict[str, Any]]]]) -> None:
    from openpyxl import Workbook

    workbook = Workbook()
    for index, (title, rows) in enumerate(sheets):
        sheet = workbook.active if index == 0 else workbook.create_sheet()
        sheet.title = title
        if rows:
            sheet.append(list(rows[0]))
            for row in rows:
                sheet.append(list(row.values()))
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def markdown_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No completed repeats yet._\n"
    headers = list(rows[0])
    output = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    output.extend("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |" for row in rows)
    return "\n".join(output) + "\n"


def export_completed_detection_table(
    table: int, output_root: Path, source_path: Path = TABLE45_CSV
) -> dict[str, Path]:
    """Export Table 4 or 5 from the already-completed repeated detections."""
    if table not in (4, 5):
        raise ValueError("Only completed detection Tables 4 and 5 can be exported")
    if not source_path.is_file():
        raise FileNotFoundError(f"Completed repeated-detection summary not found: {source_path}")
    table4, table5 = table45_rows(source_path)
    rows = table4 if table == 4 else table5
    if not rows:
        raise RuntimeError(f"No completed Table {table} rows found in {source_path}")

    aggregate_dir = output_root.resolve() / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    stem = f"paper_table_{table}_mean_sd"
    csv_path = aggregate_dir / f"table{table}_mean_sd.csv"
    json_path = aggregate_dir / f"{stem}.json"
    workbook_path = aggregate_dir / f"{stem}.xlsx"
    markdown_path = aggregate_dir / f"{stem}.md"
    write_csv(csv_path, rows)
    atomic_json(
        {
            "generated_at_utc": utc_now(),
            "source": str(source_path.resolve()),
            "statistic": "Arithmetic mean ± sample standard deviation (N-1 denominator).",
            f"table{table}": rows,
        },
        json_path,
    )
    write_workbook(workbook_path, [(f"Table {table}", rows)])
    markdown_path.write_text(
        f"# Paper Table {table}: mean ± sample SD\n\n" + markdown_table(rows),
        encoding="utf-8",
    )
    return {
        "csv": csv_path,
        "json": json_path,
        "xlsx": workbook_path,
        "markdown": markdown_path,
    }


def aggregate(output_root: Path, repeats: int, tables: tuple[int, ...]) -> int:
    aggregate_dir = output_root / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    completed_counts: list[int] = []
    json_tables: dict[str, Any] = {}
    workbook_sheets: list[tuple[str, list[dict[str, Any]]]] = []
    markdown_sections: list[str] = []

    for table in tables:
        raw = completed_table_rows(output_root, repeats, table)
        if not raw:
            continue
        if table == 2:
            order, metrics = TABLE2_ORDER, TABLE2_METRICS
        else:
            order, metrics = TABLE3_ORDER, TABLE3_METRICS
        numeric, paper = summarize(raw, order, metrics)
        completed_counts.append(len(raw) // len(order))
        json_tables[f"table{table}"] = numeric
        write_csv(aggregate_dir / f"table{table}_repeat_metrics.csv", raw)
        write_csv(aggregate_dir / f"table{table}_statistics.csv", numeric)
        write_csv(aggregate_dir / f"table{table}_mean_sd.csv", paper)
        workbook_sheets.extend(
            [(f"Table {table}", paper), (f"Table {table} raw", raw)]
        )
        markdown_sections.append(f"## Table {table}\n\n" + markdown_table(paper))

    if not completed_counts:
        return 0

    table_label = "_".join(str(table) for table in tables)
    stem = f"paper_table{'s' if len(tables) > 1 else ''}_{table_label}_mean_sd"
    atomic_json(
        {
            "generated_at_utc": utc_now(),
            "statistic": "Arithmetic mean ± sample standard deviation (N-1 denominator).",
            **json_tables,
        },
        aggregate_dir / f"{stem}.json",
    )
    write_workbook(aggregate_dir / f"{stem}.xlsx", workbook_sheets)
    markdown = (
        f"# Paper Table{'s' if len(tables) > 1 else ''} "
        + ", ".join(str(table) for table in tables)
        + ": mean ± sample SD\n\n"
        + "\n".join(markdown_sections)
    )
    (aggregate_dir / f"{stem}.md").write_text(markdown, encoding="utf-8")
    return min(completed_counts)


def table_repeat_is_complete(repeat_root: Path, table: int) -> bool:
    if not (repeat_root / f"table{table}_complete.json").is_file():
        return False
    try:
        (extract_table2 if table == 2 else extract_table3)(repeat_root, 0)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Repeat one-stage inference rows for paper Table 2, Table 3, or both."
    )
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--table", choices=("2", "3", "both"), default="both")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--vlm-retry-passes", type=int, default=10)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.vlm_retry_passes < 1:
        parser.error("--vlm-retry-passes must be at least 1")
    tables = (2, 3) if args.table == "both" else (int(args.table),)
    default_outputs = {
        (2,): DEFAULT_TABLE2_OUTPUT,
        (3,): DEFAULT_TABLE3_OUTPUT,
        (2, 3): DEFAULT_OUTPUT,
    }
    output_root = (args.output_root or default_outputs[tables]).resolve()
    if args.aggregate_only:
        count = aggregate(output_root, args.repeats, tables)
        print(f"Aggregated {count} completed repeat(s) into {output_root / 'aggregate'}")
        return 0
    if args.dry_run:
        repeat_root = output_root / "runs" / "repeat_01"
        configs = {
            key: repeat_root / "table2" / "generated_configs" / f"{key}.yaml"
            for key in ("vlm", "yolo", "ocr")
        }
        print(
            json.dumps(
                {
                    "repeats": args.repeats,
                    "tables": list(tables),
                    "table2_commands": table2_commands(configs) if 2 in tables else [],
                    "table3_commands": table3_commands(repeat_root) if 3 in tables else [],
                    "inference_only": True,
                    "vlm_retry_passes": args.vlm_retry_passes,
                    "models": VLM_MODELS,
                },
                indent=2,
            )
        )
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "experiment_manifest.json"
    settings = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "repeats": args.repeats,
        "tables": list(tables),
        "inference_method": "one_stage",
        "vlm_models": VLM_MODELS,
        "training_or_finetuning": False,
    }
    if 2 in tables:
        slp_images = len(
            [
                path
                for path in (ROOT / "data/serbian" / "images").iterdir()
                if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ]
        )
        settings["table2_dataset"] = f"Serbian ({slp_images} images)"
    if 3 in tables:
        settings["table3_datasets"] = ["OpenALPR-EU", "UC3M-LP test"]
    if manifest_path.is_file():
        old = load_json(manifest_path)
        comparable = {key: value for key, value in settings.items() if key != "created_at_utc"}
        if {key: old.get(key) for key in comparable} != comparable:
            raise RuntimeError(f"{output_root} contains an experiment with different settings")
        settings["created_at_utc"] = old.get("created_at_utc", settings["created_at_utc"])
    atomic_json(settings, manifest_path)

    status_path = output_root / "experiment_status.json"
    log_path = output_root / "experiment.log"
    status = {
        "status": "running",
        "started_at_utc": utc_now(),
        "updated_at_utc": utc_now(),
        "current_repeat": None,
        "stage": None,
        "completed_repeats": [],
        "error": None,
        "pid": os.getpid(),
    }
    if status_path.is_file():
        old_status = load_json(status_path)
        status["started_at_utc"] = old_status.get("started_at_utc", status["started_at_utc"])
    atomic_json(status, status_path)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"

    try:
        for repeat in range(1, args.repeats + 1):
            repeat_root = output_root / "runs" / f"repeat_{repeat:02d}"
            if all(table_repeat_is_complete(repeat_root, table) for table in tables):
                append_log(log_path, f"SKIP repeat {repeat}: already complete")
            else:
                status["current_repeat"] = repeat
                if 2 in tables and not table_repeat_is_complete(repeat_root, 2):
                    status["stage"] = "table2"
                    status["updated_at_utc"] = utc_now()
                    atomic_json(status, status_path)
                    append_log(log_path, f"START repeat {repeat}/{args.repeats}: Table 2")
                    configs = create_table2_configs(repeat_root)
                    for command in table2_commands(configs):
                        run_workflow_command(
                            command, log_path, env, args.vlm_retry_passes
                        )
                    rows2 = extract_table2(repeat_root, repeat)
                    atomic_json(
                        {"completed_at_utc": utc_now(), "rows": len(rows2)},
                        repeat_root / "table2_complete.json",
                    )

                if 3 in tables and not table_repeat_is_complete(repeat_root, 3):
                    status["stage"] = "table3"
                    status["updated_at_utc"] = utc_now()
                    atomic_json(status, status_path)
                    append_log(log_path, f"START repeat {repeat}/{args.repeats}: Table 3")
                    for command in table3_commands(repeat_root):
                        run_workflow_command(
                            command, log_path, env, args.vlm_retry_passes
                        )
                    rows3 = extract_table3(repeat_root, repeat)
                    atomic_json(
                        {"completed_at_utc": utc_now(), "rows": len(rows3)},
                        repeat_root / "table3_complete.json",
                    )

                atomic_json(
                    {"completed_at_utc": utc_now(), "tables": list(tables)},
                    repeat_root / "repeat_complete.json",
                )
                append_log(
                    log_path,
                    f"COMPLETE repeat {repeat}/{args.repeats}: table(s) {list(tables)}",
                )

            status["completed_repeats"] = [
                index
                for index in range(1, args.repeats + 1)
                if all(
                    table_repeat_is_complete(
                        output_root / "runs" / f"repeat_{index:02d}", table
                    )
                    for table in tables
                )
            ]
            status["current_repeat"] = None
            status["stage"] = "aggregate"
            status["updated_at_utc"] = utc_now()
            atomic_json(status, status_path)
            aggregate(output_root, args.repeats, tables)

        status["status"] = "complete"
        status["stage"] = "complete"
        status["updated_at_utc"] = utc_now()
        atomic_json(status, status_path)
        append_log(log_path, f"ALL TABLE(S) {list(tables)} REPEATS COMPLETE")
        return 0
    except Exception as exc:
        status["status"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["updated_at_utc"] = utc_now()
        atomic_json(status, status_path)
        aggregate(output_root, args.repeats, tables)
        append_log(log_path, f"EXPERIMENT FAILED: {status['error']}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
