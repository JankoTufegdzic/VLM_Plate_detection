#!/usr/bin/env python3
"""Reproduce the paired UC3M statistics quoted in the paper subsection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parents[1]

import sys

if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.external_evaluator import (  # noqa: E402
    _lcs_length,
    _maximum_assignment_score,
    _predicted_plates,
)
from src.utils import count_plates  # noqa: E402


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows_by_filename(rows: list[dict]) -> dict[str, dict]:
    return {row["filename"]: row for row in rows}


def known_character_components(
    rows: dict[str, dict], records: dict[str, dict]
) -> np.ndarray:
    components: list[tuple[float, float]] = []
    for filename, record in records.items():
        expected = record.get("plates") or []
        total = sum(len(str(plate.get("known_text") or "")) for plate in expected)
        predicted = _predicted_plates(rows[filename])
        matched = _maximum_assignment_score(
            expected,
            predicted,
            lambda plate, value: _lcs_length(
                str(plate.get("known_text") or ""), value
            ),
        )
        components.append((float(matched), float(total)))
    return np.asarray(components)


def paired_bootstrap_difference(
    left: np.ndarray,
    right: np.ndarray,
    *,
    repeats: int = 20_000,
    seed: int = 42,
) -> dict:
    observed = left[:, 0].sum() / left[:, 1].sum() - right[:, 0].sum() / right[:, 1].sum()
    generator = np.random.default_rng(seed)
    differences = np.empty(repeats)
    for repeat in range(repeats):
        indices = generator.integers(0, len(left), len(left))
        differences[repeat] = (
            left[indices, 0].sum() / left[indices, 1].sum()
            - right[indices, 0].sum() / right[indices, 1].sum()
        )
    low, high = np.quantile(differences, [0.025, 0.975])
    return {
        "difference": round(float(observed), 6),
        "difference_percentage_points": round(float(observed * 100), 3),
        "paired_image_bootstrap_repeats": repeats,
        "bootstrap_seed": seed,
        "ci95_low": round(float(low), 6),
        "ci95_high": round(float(high), 6),
        "ci95_percentage_points": [round(float(low * 100), 3), round(float(high * 100), 3)],
    }


def main() -> int:
    manifest = load_json(
        REPOSITORY_ROOT
        / "uc3m_yolo_finetuning"
        / "prepared"
        / "test_manifest.json"
    )
    records = {record["filename"]: record for record in manifest["records"]}
    expected_counts = {
        filename: len(record.get("plates") or [])
        for filename, record in records.items()
    }

    final_yolo = rows_by_filename(
        load_json(
            REPOSITORY_ROOT
            / "uc3m_yolo_finetuning"
            / "results"
            / "evaluation"
            / "n1422"
            / "yolo_ocr"
            / "fastplateocr_cct_s_v2_global"
            / "raw_results.json"
        )
    )
    all_vlm = load_json(
        REPOSITORY_ROOT
        / "results/external/model_sweep"
        / "uc3m_lp"
        / "vlm"
        / "raw_results.json"
    )
    qwen_one = rows_by_filename(
        [
            row
            for row in all_vlm
            if row["model"] == "qwen3-vl:8b-instruct"
            and row["method"] == "one_stage"
        ]
    )
    qwen_two = rows_by_filename(
        [
            row
            for row in all_vlm
            if row["model"] == "qwen3-vl:8b-instruct"
            and row["method"] == "two_stage_count_conditioned"
        ]
    )

    both_correct = yolo_only = qwen_only = both_wrong = 0
    for filename, expected in expected_counts.items():
        yolo_correct = count_plates(final_yolo[filename].get("predicted") or "") == expected
        qwen_correct = count_plates(qwen_one[filename].get("predicted") or "") == expected
        if yolo_correct and qwen_correct:
            both_correct += 1
        elif yolo_correct:
            yolo_only += 1
        elif qwen_correct:
            qwen_only += 1
        else:
            both_wrong += 1
    discordant = yolo_only + qwen_only
    mcnemar_p = binomtest(
        min(yolo_only, qwen_only), discordant, p=0.5
    ).pvalue

    final_components = known_character_components(final_yolo, records)
    one_components = known_character_components(qwen_one, records)
    two_components = known_character_components(qwen_two, records)
    output = {
        "test_images": len(records),
        "count_accuracy_final_yolo_vs_qwen_one_stage": {
            "both_correct": both_correct,
            "yolo_only_correct": yolo_only,
            "qwen_only_correct": qwen_only,
            "both_wrong": both_wrong,
            "discordant_pairs": discordant,
            "exact_mcnemar_p": round(float(mcnemar_p), 8),
        },
        "known_character_recall_final_yolo_minus_qwen_one_stage": paired_bootstrap_difference(
            final_components, one_components
        ),
        "known_character_recall_final_yolo_minus_qwen_two_stage": paired_bootstrap_difference(
            final_components, two_components
        ),
    }
    output_path = REPOSITORY_ROOT / "results/annotation/paper_statistics.json"
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
