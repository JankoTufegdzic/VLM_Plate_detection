# Codex prompt — finish the 410 → 435 migration in `v1_major_rev.tex`

Read `AGENTS.md` first; it is the working contract for this repo. Then apply exactly the nine
substitutions below to `v1_major_rev.tex` and nothing else.

## Why

Section 4 of the manuscript already reports the **435-image** results (Strict 52.18, the 35
negatives, 97.14% / 78.29%, the IoU error typology), but Section 3.1, the abstract, Table 1 and
the conclusion still describe the old **410-image / 10-negative** dataset. Line 293 contradicts
itself on its own: it says "Of the 410 images … 10 contain no license plate" and then "261
single-plate, 139 multi-plate" — those sum to 435, not 410.

The arithmetic is already consistent once the sizes are fixed:
350 readable + 50 unreadable-only + 35 no-plate = 261 single + 139 multi + 35 no-plate = **435**.

Source of truth: `analysis_round1.txt` PART 0 (UTF-16 — open with `encoding='utf-16'`) and
`HANDOFF_next_steps.md` §1.

## The nine edits

Match each `OLD` string exactly and replace with `NEW`. Every string below is unique in the file.
Do not reflow, re-wrap or re-indent anything; do not touch surrounding text.

**1. Abstract (line ~128)**
```
OLD: containing 410 images and 643 visible license plates
NEW: containing \textcolor{blue}{435} images and \textcolor{blue}{643} visible license plates
```
Note: `643` here is currently unblued even though it changed from 645 in an earlier round —
this fixes that defect against AGENTS.md §2 at the same time.

**2. Table 1, SLP row (line ~270)** — preserve the double space after the semicolon
```
OLD: & 410 images;  \textcolor{blue}{643 plates}
NEW: & \textcolor{blue}{435} images;  \textcolor{blue}{643 plates}
```

**3. Section 3.1 (line ~291)**
```
OLD: a study-specific dataset containing 410 images of Serbian license plates
NEW: a study-specific dataset containing \textcolor{blue}{435} images of Serbian license plates
```

**4. Section 3.1 (line ~293)** — two numbers in one sentence
```
OLD: Of the 410 images, 350 contain at least one readable plate, 50 contain visible plates for which no complete registration can be read, and 10 contain no license plate.
NEW: Of the \textcolor{blue}{435} images, 350 contain at least one readable plate, 50 contain visible plates for which no complete registration can be read, and \textcolor{blue}{35} contain no license plate.
```

**5. Section 3.1, bounding-box paragraph (line ~297)** — this whole paragraph is already inside
one `\textcolor{blue}{...}`, so add **no** new blue here
```
OLD: yielding 534 boxes across 384 of the 410 images
NEW: yielding 534 boxes across 409 of the 435 images
```

**6. Section 4.5, limitation one (line ~592)** — already inside blue, add no new blue
```
OLD: restricted to the 384-image localization subset
NEW: restricted to the 409-image localization subset
```

**7. Section 4.4 (line ~602)** — already inside blue, add no new blue
```
OLD: and, with 410 images, is too small
NEW: and, with 435 images, is too small
```

**8. Conclusion (line ~760)**
```
OLD: A study-specific dataset of 410 images containing \textcolor{blue}{643} visible plates
NEW: A study-specific dataset of \textcolor{blue}{435} images containing \textcolor{blue}{643} visible plates
```

That is nine number changes across eight sites (edit 4 carries two).

## Verify before reporting done

```bash
git diff v1_major_rev.tex          # only the eight lines above may appear
```

```python
import re
s = open('v1_major_rev.tex', encoding='utf-8').read()

d = 0
for i, c in enumerate(s):
    if c == '{' and (i == 0 or s[i-1] != '\\'): d += 1
    if c == '}' and (i == 0 or s[i-1] != '\\'): d -= 1
print('brace depth', d)                       # must be 0
print('blue', s.count('textcolor{blue}'))     # must be 149 (was 142)
print('stray 410', s.count('410'))            # must be 0
print('stray 384', s.count('384'))            # must be 0
print('blank-line blue',
      len(re.findall(r'\\textcolor\{blue\}\{[^{}]*\n\s*\n', s)))   # must be 0
```

The manuscript **cannot be compiled here** — `Definitions/` and `figures/` are absent. Never
claim a successful build; verification is by inspection only.

## Do not do

- Do not touch the response letter `.docx` in this pass.
- Do not add a sentence announcing that the dataset was expanded during revision — the expansion
  belongs in the response letter (comment 1.5), not in Section 3.1.
- Do not change any other number, reflow any line, or `git commit`.

## What comes after this (do not start without being asked)

1. Refresh three already-written responses in `Response to reviewer comments - round 1.docx`
   against the 435 results: **1.5** and **2.1** both still say "384 of the 410" → "409 of 435";
   **2.6** still quotes Tesseract strict "8.05%" → **13.33%** (the .tex is already correct).
2. Write the outstanding responses **1.3** and **2.7** — both are already analysed in the
   manuscript, numbers in `analysis_round1.txt` PART 3 and PART 4.
3. **1.1** is untouched. **1.2** and **2.2** need runs first. **2.9** and **2.11** are blocked on
   author decisions.
4. The *Summary of Changes* at the top of the letter is still boilerplate from an unrelated paper
   (kernel fusion, T4/A100, FP16). Rewrite it last. The editor reads it first.

## Table 3 re-run — the command

Entry script is `run_table3.py`; it forwards to `run_repeated_paper_tables.py --table 3`.

```powershell
cd C:\Users\mdodovic\Desktop\CV_Plate_recognition
.\.venv\Scripts\python.exe -u run_table3.py --repeats 3 --output-root repeated_table3_results_sept
```

**Use a new `--output-root`.** Pointing at the existing `repeated_table3_results/` will not
re-run anything — the script resumes completed repeats, and raises
`RuntimeError: <dir> contains an experiment with different settings` if the config differs. The
August results are the only baseline for that table; keep them.

Flags: `--vlm-retry-passes` defaults to 10 and is not needed. `--dry-run` prints the command
list without executing. `--aggregate-only` re-aggregates already-finished repeats without
re-running inference.

### `--repeats 3` — two consequences

**1. The output directory is locked to 3.** `repeats` is written into
`experiment_manifest.json` and compared on every subsequent invocation, so this directory can
never be extended to 10 later: re-running with `--repeats 10` against the same
`--output-root` raises `RuntimeError: ... contains an experiment with different settings`.
Going to 10 afterwards means starting a fresh directory and re-running all 10 from scratch —
the 3 completed repeats cannot be reused. If there is any chance 10 will be wanted, run 10 now.

**2. It contradicts the stated protocol.** Section 4 of the manuscript and `AGENTS.md` §6 both
assert that every inference evaluation was repeated **10 times** and that all reported values
are arithmetic means over those 10 runs. A 3-repeat Table 3 makes that sentence false, and
reviewer comment 2.2 is specifically about run-to-run variability, so this is the one place a
reviewer is most likely to look. If Table 3 is published from 3 repeats, the protocol sentence
in Section 4 must be narrowed to say so explicitly, in blue, and the Table 3 caption should
state the repeat count. Do not silently leave the "10 times" claim standing.

### Correction to `HANDOFF_next_steps.md` §2

The handoff states that external datasets are missing and that a Table 3 re-run needs
OpenALPR-EU re-downloaded and UC3M-LP fetched manually first. **This is wrong.** Both are
present on disk:

* `other_datasets/OpenALPR-EU/` — 108 image + label pairs (11 `eu*.jpg`, 97 `test_*.jpg`),
  exactly the 108 images the paper reports.
* `other_datasets/UC3M-LP/UC3M-LP/` — `train/` and `test/` splits, 2.06 GB.

Nothing needs downloading. The run can start as soon as the Ollama runtime is up. That
paragraph in the handoff should be corrected.

### Expect fragility

The last launcher attempt aborted at repeat 2 with
`EXPERIMENT FAILED: RuntimeError: Table 2 Ministral 3 14B has 1 inference error(s)` — a single
inference error fails the whole experiment, so Ollama must stay healthy across all 10 repeats.
Repeat 2 of Table 2 alone took 75 minutes; budget accordingly.

### Decision this run forces

Re-measuring Table 3 on the current runtime resolves the two-campaigns problem in
`HANDOFF_next_steps.md` §2, which the author had decided **not** to disclose. If the re-run
completes, limitation four in §4.5 and the §4.2 cross-dataset hedge can be removed. Do not
remove them pre-emptively, and do not start this run without the author's go-ahead — it changes
a decision already taken.

## Also worth fixing while you are in the repo

`AGENTS.md` §6 still lists the pre-435 headline figures (Strict 49.02 / EM 57.71 / RR 61.43,
"≈16× faster", 410 images, 645 plates, 446 readable, 10 no-plate). The manuscript now carries
52.18 / 58.00 / 62.16 and "≈13×". That guardrail list is what a future agent will check numbers
against, so it should be brought in line — but flag it to the author rather than editing silently.
