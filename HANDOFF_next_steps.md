# Handoff — MDPI *Electronics* round-1 revision

Read `AGENTS.md` first; it is the working contract. This file records where the revision
stands on 2026-09-09 and what remains. Companion files: `Reviewer_mitigation_plan_round1.md`
(all 18 comments), `corrected_numbers_round1.md` (the earlier count-correction audit),
`Revision_run_plan.xlsx` (run schedule), `analysis_round1.txt` (latest analysis output,
UTF-16 — read with `encoding='utf-16'` or re-generate).

---

## 1. State of the dataset — settled, do not change

410 → **435 images**: 25 verified plate-free images were added as negatives
(`NONE--10 .. NONE--35`). One candidate, `--112.jpeg`, was rejected because it contains
legible plates; it sits in `NONE_PLATES/rejected_contains_plates/`.

| Quantity | Value |
|---|---|
| Images | 435 |
| Plates / readable / unreadable | 643 / 444 / 199 |
| No-plate / single-plate / multi-plate images | 35 / 261 / 139 |
| Bounding boxes | 596 total |
| Localisation subset | 409 images, 534 boxes |
| Excluded from localisation | 26 images, 47 plates not reproducibly delineable |

Two filename errors were found and fixed during revision: `BG2407_ON` and
`BG186CZ_BG2128LO_BG2583_CU` each encoded **one** registration as two plates. Totals moved
645→643 and 446→444. `dataset/count_corrections.json` records this.

**`dataset/name_history.json` is critical.** Filenames were changed during revision. Any
re-scoring of results produced **before** 2026-09-08 must map current names through it, or
the ground truth silently mismatches.

---

## 2. Runs

| Run | Status | Location |
|---|---|---|
| Table 2, 435 images, 10 repeats | **DONE** 2026-09-09 | `repeated_table2_results_435/` |
| Table 2, 410 images, 10 repeats | superseded, **keep** | `repeated_table2_results/` |
| Table 3 (OpenALPR-EU, UC3M-LP) | **August only — not re-run** | `repeated_table3_results/` |
| Prompt ablation, two-stage arm (comment 1.2) | **not run** | config ready: `config_two_stage.yaml` |
| Multi-seed budget study (comment 2.2) | **not run** | `run_seed_sweep.py --seeds 7 13 21 --sizes 50 200 400 1422` |

Never delete `repeated_table2_results/` (no suffix): it is the baseline that proves a
recomputation is faithful. Standard practice here is to re-score with the *old* ground truth
first and confirm it reproduces published values exactly, before trusting any new number.

### Known issue: two measurement campaigns
Table 2 was produced in September, Table 3 and the budget study in August. Between them the
local Ollama runtime was updated. Proof: `--1.jpg` under deterministic `glm-ocr:latest`
returned `{"plates": ["BG1300UH"]}` in August and `{"plates": []}` in September, while the
deterministic YOLO detection for the same image is byte-identical (confidence 0.496094).
Effect on exact match: YOLO+FastPlateOCR 0.00, MiniCPM-V +7.74, GLM-OCR −6.86.

**The author decided not to re-run Table 3 and not to disclose this in the paper.** Two
hedges remain in the text (§4.2 restricts cross-dataset claims to the leading approaches;
§4.5 limitation four). If the author later wants the disclosure removed entirely, note that
§4 still claims evaluations were repeated "under identical configurations", which is not
accurate across tables; narrowing it to "within each experiment" is the cheapest fix.

**External datasets are missing** (`other_datasets/` holds only a CSV and the downloader),
so a Table 3 re-run needs OpenALPR-EU re-downloaded and UC3M-LP fetched manually first.

---

## 3. Responses written so far (10 of 18)

In `Response to reviewer comments - round 1.docx`, each one paragraph, opening `[Accepted]`:
**1.4, 1.5, 1.6, 1.7, 2.1, 2.3, 2.4, 2.5, 2.6, 2.8.**

Three need refreshing against the 435-image results:

* **1.5** — was written before the negatives were evaluated. Now has real data: on the 35
  no-plate images the YOLO pipeline returned an empty prediction 97.14% of the time, Gemma 3
  **0%** (it predicted a plate in every one), MiniCPM-V 8.00%, Qwen3-VL 78.29%.
* **2.1** — says "534 boxes covering 384 of the 410 images"; now **409 of 435**.
* **2.6** — quotes Tesseract strict 8.05% vs EM 0.57%; strict is now **13.33%**.

---

## 4. What to do next

### 4.1 Verify first
```powershell
python -c "s=open('v1_major_rev.tex',encoding='utf-8').read(); d=0
for i,c in enumerate(s):
    if c=='{' and (i==0 or s[i-1]!='\\'): d+=1
    if c=='}' and (i==0 or s[i-1]!='\\'): d-=1
print('brace depth',d,'| blue',s.count('textcolor{blue}'))"
```
Depth must be 0. Roughly 110 blue passages are expected. The manuscript **cannot be compiled
here** — `Definitions/` and `figures/` are absent — so verification is by inspection only.

### 4.2 Write the outstanding responses
**1.3** and **2.7** are analysed in the manuscript but have no response text yet; **1.1** is
untouched. Manuscript numbers to cite (all from `analyze_round1.py`, which re-derives them
from stored predictions):

* Error attribution, localisation subset: 464 of 534 plates found at IoU 0.50, 70 missed,
  55 false positives, precision 89.40%, recall 86.89%; recognizer correct on 63.75% of
  readable plates. Most end-to-end failures are transcription, not localisation.
* Multi-plate subset: recall 82.05%, precision 93.33%, transcription 54.24%.
* Qwen3-VL on 139 multi-plate images: 13.88% fully correct, 31.80% right count with wrong
  text, 50.94% under-count, 3.38% over-count, 0% malformed. Dominant VLM failure is
  **omission**, not hallucination or ordering. Gemma 3 and MiniCPM-V instead over-predict in
  51.51% and 46.04%.

Response style is set in `AGENTS.md` §3: **one paragraph, 4–6 sentences, ~150–220 words**,
section pointers not verbatim quotes, no opening thanks. Use `python-docx`, Times New Roman
10 pt, JUSTIFY, and set `run.font.name`/`run.font.size` explicitly on every run.

### 4.3 Then
1. Run the two-stage ablation (`config_two_stage.yaml`) → answer **1.2**.
2. Run the seed sweep → answer **2.2**; its response should carry the reproducibility point.
3. **2.9** — author has not chosen a title option (keep + scope clause, or rename).
4. **2.11** — blocked: needs the real ChatGPT version, "5.6" does not exist.
5. **Summary of Changes** at the top of the letter is still boilerplate from an unrelated
   paper (kernel fusion, T4/A100 GPUs, FP16). Must be rewritten last, from what actually
   changed. The editor reads it first.

---

## 5. Standing rules

* Never invent a number; every figure traces to a results file in this repo.
* Mark only the changed fragment in `\textcolor{blue}{...}`; whole-sentence blue only for
  genuinely new sentences; deletions are silent and carry no blue.
* Table notes are for abbreviations only — clarifications belong in body text.
* Do not reorder or renumber sections, tables or figures. New tables go after the last
  existing one.
* Table 2 is no longer sorted by strict success: GLM-OCR (10.80) now falls below
  YOLO11x + EasyOCR (12.87). The author has not decided whether to regroup it as a
  specialised baseline, which is how comment 2.5 now describes it.
