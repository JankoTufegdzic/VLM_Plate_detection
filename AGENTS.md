> Repository layout update: manuscript files now live in `paper/`, configurations and model registries in `configs/`, datasets in `data/`, and experimental outputs in `results/`. Run entry points as `python scripts/<name>.py`. See `README.md` and `docs/layout-migration.json` for exact paths. Earlier filenames below refer to those relocated files.

# AGENTS.md — MDPI *Electronics* major-revision workflow

Repository for the manuscript **"YOLO-OCR vs. Vision-Language Models under Limited Data
Availability: A Car-Plate Recognition Case Study"** (MDPI *Electronics*, major revision, round 1).

The paper is **already written and submitted**. The only job in this repo now is to
**address reviewer comments** — one comment at a time, on the user's instruction.

---

## 1. Files that matter

| File | Role |
|---|---|
| `v1_major_rev.tex` | **The manuscript. Edit this file in place.** Single-file LaTeX, MDPI `Definitions/mdpi` class. |
| `Electronics_WIP_CarPlates.pdf` | Compiled PDF of the current manuscript. Use it to locate text, read tables/figures, and cite page numbers. |
| `Response to reviewer comments - round 1.docx` | **The point-by-point response letter.** Already contains all Comment/Response placeholders. Edit in place. |
| `literature.bib` | Bibliography. Add new references here only. |
| `repeated_table*_results/`, `results*/`, `external_validation/`, `incremental_*/`, `new_datasets_results_/`, `results_vlm_prompt_ablation/` | Raw experimental outputs. **Every number in the paper must come from here.** |
| `run_*.py`, `src/` | Experiment code. Read it to describe methodology accurately; re-run only if the user asks. |

**Not present in this repo:** `Definitions/` (MDPI class files) and `figures/`.
The manuscript therefore **cannot be compiled here**. Never claim a successful build.
Validate LaTeX by inspection and by the brace/environment checks in §5 instead.

---

## 2. The one rule: mark every change in blue

Every piece of **new or modified** text in `v1_major_rev.tex` must be wrapped in:

```latex
\textcolor{blue}{...}
```

* `xcolor` is loaded by the MDPI class and again in the preamble — no new package needed.
* Wrap **only the part that actually changed**. If a clause, a figure, or a few words were
  edited inside an otherwise untouched sentence, blue that fragment alone — not the
  surrounding sentence. Reviewers should be able to see at a glance exactly what moved.
* Whole-sentence or whole-paragraph blue is correct **only** when the whole sentence or
  paragraph is new or was rewritten end to end.
* **Deletions are silent.** Removed text is simply deleted — no strikeout, no `%`-commented
  leftovers, no `\sout`. What was removed is explained in the response letter instead.
  A sentence that only lost a clause therefore carries **no** blue at all.
* Text that is untouched stays untouched. Do not reflow, re-wrap, or re-indent surrounding
  lines — that pollutes the git diff and hides the real change.

### Where blue goes in tricky places

| Situation | How to mark |
|---|---|
| New whole paragraph | `\textcolor{blue}{Full paragraph text.}` on its own — never let a blank line fall inside the braces. |
| Several new paragraphs in a row | Mark each paragraph with its own `\textcolor{blue}{...}`. `\textcolor` **cannot span a blank line**. |
| New `\item` in a list | `\item \textcolor{blue}{Item text.}` |
| Whole new list / environment | Put `{\color{blue} ... }` around the environment, or blue each `\item` individually. Do **not** wrap `\begin{...}...\end{...}` inside `\textcolor{...}{}`. |
| New table row | Wrap each cell's content: `\textcolor{blue}{Value}` per cell. Do not wrap the `\\` or `&`. |
| Whole new table/figure | Blue the caption text and every cell; leave `\label`, `\toprule`, `\midrule`, `\includegraphics` uncolored. |
| Changed number inside an existing sentence | Blue the **number alone**: `\textcolor{blue}{643}`. Do not colour the surrounding sentence. |
| Changed clause inside an existing sentence | Blue the clause alone, including its leading comma if the comma is new. |
| Math | `\textcolor{blue}{$...$}` for inline; for display math use `{\color{blue} \begin{equation}...\end{equation}}`. |
| New section heading | `\section{\textcolor{blue}{Title}}` and keep `\label{}` outside the color. |
| New `\cite{}` | Include it inside the blue sentence. Never color a `\label`, `\ref`, or `\cite` key by itself. |
| Abstract / keywords | Same rule — blue the revised sentence. |

### Never color these
`\label{}`, `\ref{}`/`\cref{}`, `\cite{}` keys, `\caption` *macro* (color the caption text
inside it), `\toprule`/`\midrule`/`\bottomrule`, `lstlisting` bodies, `\begin`/`\end` tokens,
or anything in the preamble.

### Sanity check after every edit
```bash
grep -c "textcolor{blue}" v1_major_rev.tex          # count should only go up
grep -n "textcolor{blue}" v1_major_rev.tex          # eyeball each site
```
Braces must balance inside each `\textcolor{blue}{...}`; if the added text contains `{}`
(e.g. `\SI{}{}`, `\cite{}`), count them.

---

## 3. Response letter: `Response to reviewer comments - round 1.docx`

Structure already exists. Fill in the `Response X.Y:` paragraphs — do not restructure
the document, do not renumber comments, do not delete the editor section.

**Required response format — every response starts with `[Accepted]`:**

> **Response 2.1: [Accepted]** *<what was done, where, and the quoted new text>*

**One paragraph per response. No exceptions.** Reviewers read dozens of these; concision is
the courtesy. Aim for 4–6 sentences, roughly 150–220 words.

Each response should contain, in this order:

1. `[Accepted]` (bold, immediately after the bold `Response X.Y: ` prefix).
2. What concretely changed: which section/subsection, which table or figure.
3. Where the reviewer can find it in the manuscript — a section pointer, **not** a long
   verbatim quotation. The blue text in the revised PDF is the quotation.
4. If something was *not* fully done, say so plainly and give the reason.

No opening thanks, no restating the comment back to the reviewer, no closing pleasantries —
the letter's preface already thanks the reviewers collectively.

**Formatting to preserve** (the file uses direct run formatting, no custom styles):

* Font: **Times New Roman, 10 pt** (`Pt(10)`), paragraph alignment **JUSTIFY**.
* `Comment X.Y:` and `Response X.Y:` prefixes are **bold**; `[Accepted]` is **bold**.
* Response body text is not bold.
* Edit with `python-docx` (installed). Add runs with explicit
  `run.font.name = 'Times New Roman'` and `run.font.size = Pt(10)` — inherited formatting
  is unreliable here.

**Known defect to fix before final delivery:** the *Summary of Changes* bullets (paragraphs
~8–13) are boilerplate copied from an unrelated paper (they talk about kernel fusion, T4/A100
GPUs, FP16 arithmetic). They must be rewritten to describe *this* paper's actual revisions
once the comments are addressed. Flag this to the user; do not silently rewrite it early.

---

## 4. Working protocol

The user drives. Per revision comment:

1. **Wait for the user to give the comment.** Do not pre-emptively work through the reviewer
   list — the user has explicitly asked to go comment by comment, together.
2. **Locate** the relevant text in `v1_major_rev.tex` (and check the PDF for how it renders).
3. **Propose** the change in chat first: the exact old text and the exact proposed new text.
   Keep it short. Get agreement before editing when the change is more than a sentence.
4. **Edit** `v1_major_rev.tex`, blue-marked per §2.
5. **Write** the matching `Response X.Y: [Accepted] ...` into the .docx.
6. **Report** in one or two lines: what changed, where, and any number that needs verifying.

Do not batch multiple comments without being asked. Do not "improve" unrelated prose.

---

## 5. Verification checklist (run before saying a change is done)

```bash
cd /path/to/CV_Plate_recognition

# 1. Diff review — only intended lines should appear
git diff v1_major_rev.tex

# 2. Brace balance of the whole file
python3 - <<'PY'
s=open('v1_major_rev.tex',encoding='utf-8').read()
d=0; bad=[]
for i,c in enumerate(s):
    if c=='{' and (i==0 or s[i-1]!='\\'): d+=1
    if c=='}' and (i==0 or s[i-1]!='\\'):
        d-=1
        if d<0: bad.append(i)
print('final depth',d,'negatives',bad[:5])
PY

# 3. No blue block accidentally spans a blank line
grep -Pzo '\\textcolor\{blue\}\{[^{}]*\n\n' v1_major_rev.tex

# 4. Every \label referenced, every \ref defined
grep -o '\\label{[^}]*}' v1_major_rev.tex | sort -u
grep -o '\\ref{[^}]*}'   v1_major_rev.tex | sort -u

# 5. Every new \cite key exists in literature.bib
```

Since the paper cannot be compiled here, **state explicitly** in the final report that the
user should compile on Overleaf/MDPI template before resubmission.

---

## 6. Factual guardrails — never invent numbers

Any numeric claim added to the paper must be traceable to a file in this repo. Never estimate,
interpolate, or "reasonably assume" a result. If a reviewer asks for a number that does not
exist yet, say so and offer to run the experiment (`run_repeated_paper_tables.py`,
`run_table2.py`…`run_table5.py`, `run_external_validation.py`, `run_yolo_ocr_analysis.py`).

Numbers currently asserted in the manuscript — keep every mention consistent:

* **SLP dataset:** 410 images, 645 visible plates, 446 readable, 199 unreadable,
  285 distinct registration strings.
* **Image composition:** 350 with ≥1 readable plate, 50 with only unreadable plates,
  10 with no plate; 260 single-plate, 140 multi-plate (2–9 plates).
* **Headline results:** YOLO11x + FastPlateOCR — Strict 49.02%, EM 57.71%, RR 61.43%;
  ≈16× faster than Qwen3-VL. UC3M-LP: KCR 97.07%, MPC 0.61%, VLM count accuracy 95.29%.
* **Protocol:** every inference evaluation repeated **10 times**; all reported values are
  arithmetic means over those 10 runs.
* **Models:** YOLO11x detector; 4 OCR backends; 6 locally hosted open-weight VLMs;
  external validation on OpenALPR-EU and UC3M-LP; annotation-budget study on UC3M-LP.

If an edit changes any of these, grep for **every** occurrence (abstract, introduction,
results, discussion, conclusion) and update all of them in blue.

---

## 7. Style rules for added text

* Match the existing voice: formal, third person, past tense for what was done, present tense
  for what the data show. No first-person singular. "We" is used and is fine.
* MDPI/British-neutral academic English; em-dashes as `---`, en-dashes as `--`
  (note the paper writes "vision--language", "detector--OCR", "Accuracy--Efficiency").
* Percentages as `49.02\%`. Escape `%`, `&`, `_`, `#`.
* Non-breaking references: `Table~\ref{...}`, `Figure~\ref{...}`, `Section~\ref{...}`.
* Do not add hedging filler ("it is worth noting that", "importantly"). Reviewers punish it.
* Keep additions tight. A major-revision answer is usually 2–5 sentences, not a new subsection,
  unless the reviewer explicitly asked for new analysis.
* New references go in `literature.bib` with a key in the existing style
  (`authorYEARkeyword`, e.g. `laroca2021efficient`).

---

## 8. Hard don'ts

* Don't touch the preamble, author list, affiliations, funding, or `\authorcontributions`
  unless the user asks.
* Don't change results tables' numbers without a source file backing the new value.
* Don't reorder or renumber sections, tables, or figures — reviewers navigate by number.
* Don't remove the `\begin{comment}` appendix block; it is intentionally disabled.
* Don't run long experiments or `git commit`/`git push` unless the user asks.
* Don't reformat, re-wrap, or "tidy" the .tex file.
* Note: `\textcolor{blue}` markup is **for the review copy only** — it will be stripped for the
  camera-ready version. Keep it easy to strip (uniform `\textcolor{blue}{...}`, no ad-hoc
  `{\color{blue}` unless §2 requires it).

## Imported Claude Cowork project instructions
