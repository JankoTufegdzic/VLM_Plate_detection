# Mitigation plan — Reviewers 1 and 2, round 1

All 18 comments are **accepted**. Each entry below states what changes in `v1_major_rev.tex`,
what new analysis is needed, and which file in this repo supplies the numbers.
Nothing here is estimated: every figure quoted is already in a results file, or is marked
**NEW RUN** / **NEEDS INPUT**.

Placement decision: new tables go **inline in the Results**, per your instruction.
Consequence: current Tables 3–5 and Figures 2–3 shift by one or two numbers. Handled by
adding one sentence at the top of the response letter mapping old to new numbers.

---

## Reviewer 1

### Comment 1.1 — Plate-specific priors vs. general-purpose VLMs
**Accept.** The asymmetry is real and must be stated, not defended away.

- **Manuscript:** new paragraph at the head of §4.5 *Discussion*, plus one rephrased sentence
  in the Abstract and one in the Conclusion. Content: YOLO11x is the MorseTechLab
  *license-plate-specific* checkpoint and FastPlateOCR is trained on plate text, whereas the
  VLMs are general-purpose and strictly zero-shot. The comparison is therefore
  **deployment-oriented** — what a practitioner can obtain off the shelf under limited data —
  and not a claim about the intrinsic capacity of either paradigm.
- Reinforce with two facts already in the paper: swapping only the OCR backend moves strict
  success from 49.02 % to 7.56 % on identical detections, and GLM-OCR (text-specialised,
  see 2.5) sits between the two families. Both show the result tracks *task-specific
  supervision*, not architecture family.
- **Evidence:** `repeated_table2_results/aggregate/table2_mean_sd.csv`. No new run.

### Comment 1.2 — Prompt sensitivity, generation settings, parsing rules
**Accept.** The paper currently contains no prompt or decoding description at all — §1 even
promises it ("Section 3 describes the … inference configurations"), so this is a genuine gap.

- **Manuscript:** new subsection §3.2 *Model configuration and prompting* (appended after the
  dataset subsection, so no existing subsection is renumbered), containing:
  the verbatim one-stage prompt; the two-stage `count_prompt` and count-conditioned
  `recognition_prompt`; Ollama settings (context 8192 tokens, max image dimension 1920 px,
  120 s timeout, default decoding parameters); and the output-parsing rules (strict JSON
  `{"plates": [...]}`, `null` for a visible-but-unreadable plate, uppercase alphanumerics,
  no separators, malformed output counted as failure — not retried).
- **Prompt ablation:** we already ran one-stage vs. two-stage count-conditioned prompting for
  **all six VLMs**. Report it as a new inline table in §4 and state the conclusion: the
  ranking is stable, and two-stage count conditioning does **not** rescue the VLMs
  (e.g. Gemma 3: strict 25.61 % one-stage vs. 21.22 % two-stage; count accuracy 50.24 % vs.
  38.78 %, at 2× the latency).
- **Evidence:** `config.yaml`, `src/detector.py`, `results_vlm_prompt_ablation/evaluation_summary.json`.
- **Flag:** the ablation is a **single run**, while Tables 2–3 are 10-run means. Either label
  the ablation table explicitly as single-run, or re-run it 10× for consistency (**NEW RUN**,
  cheap — inference only).

### Comment 1.3 — Error-type analysis (detection vs. cropping vs. OCR)
**Accept.** Fully computable from stored per-image outputs; no new inference needed.

- **Manuscript:** new inline table in §4.1 plus one interpreting paragraph.
- **Analysis:** for every image, classify the YOLO11x + FastPlateOCR outcome into
  (i) *localisation-side* failure — detected plate count below ground truth (missed plate);
  (ii) *over-detection* — count above ground truth;
  (iii) *recognition-side* failure — count correct but at least one registration wrong;
  (iv) fully correct. The same 2×2 (count correct/wrong × text correct/wrong) is produced for
  Qwen3-VL, which makes the two paradigms directly comparable on failure structure.
- Add 3–4 representative failure crops as a small figure (crops already exist on disk).
- **Honesty clause required:** without ground-truth boxes the detection-side attribution is
  inferred from *counts*, not IoU. State that plainly; it is also what 2.1 is about.
- **Evidence:** `repeated_table2_results/runs/repeat_01/table2/yolo_ocr/fastplateocr_cct_s_v2_global/raw_results.json`
  (per-image detections, boxes, confidences, per-crop OCR text) and `.../vlm/raw_results.json`.
  Requires a short new analysis script — no model re-execution.

### Comment 1.4 — Definition of "strict end-to-end success"
**Accept.** Same underlying request as 2.6; answered once, cited twice.

- **Manuscript:** new subsection §4.1 *Evaluation protocol* (before the results discussion),
  giving the exact rules implemented in `src/evaluator.py`:
  - **Strict** — over all **410** images. Requires *both* predicted plate count = ground-truth
    visible plate count *and* every readable ground-truth registration present in the prediction.
  - **EM** — over the **350** images containing readable text. Requires every readable
    registration to be present; the count is not constrained and extra predictions are ignored.
  - **RR** — over the **446** readable plate instances.
  - **CA** — over all 410 images; exact count match.
  - **Multi-plate matching** is order-independent and duplicate-aware (multiset containment):
    a registration appearing twice in ground truth must be predicted twice; one prediction
    matches one ground-truth instance.
  - **Duplicate/extra predictions** are ignored by EM and RR but penalised by CA and hence by
    Strict. **Unreadable plates** contribute to the count but their text is never scored.
- **Evidence:** `src/evaluator.py` (`output_is_good`, `readable_text_exact_match`,
  `readable_plate_match_details`). No new run.

### Comment 1.5 — Only 10 no-plate images
**Accept.** Two-part answer: weaken the claim *and* add real negative-case evidence.

- **Manuscript:** rewrite the no-plate paragraph in §4.1 to state explicitly that 10 images
  cannot support a comparative false-positive conclusion, and remove any inferential wording.
- **Substitute evidence** (much larger samples, all already computed):
  - over-count rate across all 410 SLP images (predictions exceeding ground truth) per model;
  - the 50 unreadable-only images, where any transcribed registration is by construction a
    hallucination;
  - UC3M-LP over-count behaviour on 395 images — the detector's precision of 93.63 % at the
    final budget is a false-positive measurement on a far larger sample.
- **Evidence:** SLP raw results as in 1.3; `uc3m_yolo_finetuning/results/evaluation/*/yolo/*/per_image_results.csv`
  (`count_bias` column). Also feeds 2.3.

### Comment 1.6 — Budget study fine-tunes only the detector
**Accept.** The reviewer's reading is correct and the framing should say so.

- **Manuscript:** rewrite the opening research question of §5 to
  "how many target-domain **localisation** annotations …", add an explicit sentence that the
  study measures *localisation-adaptation* data efficiency with a frozen recognizer, not the
  data efficiency of the complete system, and mirror it in the Conclusion and Abstract.
- Give the reason the recognizer was not adapted: UC3M-LP transcriptions are GDPR-anonymised,
  so no full-string supervision exists for OCR fine-tuning on that dataset. This turns a
  weakness into a stated design constraint.
- Add OCR adaptation to future work.
- **Evidence:** none needed (§5 already documents the frozen `cct-s-v2-global-model`).

### Comment 1.7 — KCR 97.07 % vs. MPC 0.61 %
**Accept.** Also delete the implied "crossover = surpassing the VLM" reading.

- **Manuscript:** expand the KCR/MPC paragraph in §5 and re-word the Abstract clause
  "enabling it to surpass zero-shot VLMs in character recovery" to make the partial-credit
  nature explicit.
- **Analysis:** decompose MPC failures into (a) wrong predicted length and (b) correct length
  but ≥1 visible character wrong. This shows directly why near-perfect character recall
  coexists with ~0 % full-pattern compatibility.
- State plainly: **no claim of complete-registration parity with the VLM is made on UC3M-LP,**
  and KCR is reported only because anonymisation forbids EM and CER.
- **Evidence:** `uc3m_yolo_finetuning/results/evaluation/n1422/yolo_ocr/…` per-plate predictions.
  Small analysis script, no re-inference.

---

## Reviewer 2

### Comment 2.1 — Missing bounding-box annotations
**Accept — box layer delivered and reconciled.** Status as of the dataset pass:
381 of 410 images carry verified boxes (528 boxes) and form the localisation subset;
29 images are excluded because 50 counted plates are not yet delineated. The filename
counting layer is unchanged and still reproduces 645 / 446 / 199 / 10 / 260 / 140 exactly,
so no published number moves. See `dataset/LABELS_README.txt` and
`dataset/localization_subset.json`. This already satisfies the reviewer's own wording,
which asks for boxes "for a subset of images".

- **Manuscript:** update Table 1 (SLP row: "Image-level plate counts; no bounding boxes" →
  boxes available), §3.1, the contributions list, and the limitations paragraph in §4.5.
- With boxes, we can additionally report SLP localisation metrics (precision/recall/F1@0.50,
  AP50, mean IoU) and convert the 1.3 error analysis from count-inferred to **IoU-verified**
  attribution — which answers 1.3, 1.5 and 2.7 far more strongly.
- **NEEDS INPUT:** the annotations are not in this repo (`dataset/` holds 410 images and no
  label files). Drop them in (YOLO-format `.txt` or COCO JSON) and I will run the evaluation.
- **NEW RUN:** SLP localisation evaluation — detector inference already exists, so this is a
  scoring pass, not re-inference.
- If we also fine-tune YOLO on SLP, item (b) of the comment is answered too; that is a larger
  decision, since SLP is currently positioned as an evaluation-only set.

### Comment 2.2 — Single subset order and single seed
**Accept.** Needs care — the standard deviations we already have do **not** answer this comment.

- What exists: 10 repeats per budget, but they are **inference-only replays of one fixed
  checkpoint**, so every accuracy SD is exactly `± 0.00`
  (`uc3m_yolo_finetuning/repeated_detection_results/aggregate/detection_metrics_mean_sd.csv`).
  Printing `± 0.00` against a comment about *training* variance would read as evasive and
  invites a round-2 rejection on the same point.
- Where our SDs *are* genuine and worth adding: **Tables 2 and 3**, whose repeats include VLM
  stochasticity — e.g. Qwen3-VL strict 40.12 ± 0.73, Qwen3.5 32.85 ± 1.44, MiniCPM-V
  16.12 ± 1.18 (`repeated_table2_results/aggregate/table2_mean_sd.csv`,
  `repeated_table3_results/aggregate/table3_mean_sd.csv`). Adding these strengthens the paper
  and should be done regardless.
- **Recommended answer to 2.2:** (i) add mean ± SD to Tables 2–3; (ii) state precisely what
  the ten repeats do and do not capture — inference stochasticity, not subset composition;
  (iii) **NEW RUN**: re-fine-tune at 3 seeds × 4 budgets (50 / 200 / 400 / 1422 ≈ 12 runs) and
  report mean ± SD at the crossover region; (iv) explicitly downgrade every crossover claim to
  descriptive until (iii) lands.
- If no compute is available, (i)+(ii)+(iv) alone is still an acceptable "accepted" answer,
  but the reviewer's specific request goes unmet and must be said out loud.

### Comment 2.3 — Counting errors: false positives vs. false negatives
**Accept.** Directly computable.

- **Manuscript:** new inline table in §5 decomposing count errors into over-count and
  under-count rates for YOLO11x + FastPlateOCR at each budget and for Qwen3-VL, plus a
  rewritten conclusion sentence.
- **Expected finding to state honestly:** if the decomposition shows the VLM mainly avoids
  *false positives*, we replace "VLMs retain a counting advantage" with the mechanism the
  reviewer proposes — holistic scene interpretation suppresses spurious plate-like regions —
  rather than an unexplained "better at counting".
- **Evidence:** `count_bias` in `uc3m_yolo_finetuning/results/evaluation/n*/yolo/*/per_image_results.csv`;
  detector precision/recall already in Table 5; VLM per-image counts in `external_validation/results/uc3m_lp_*`.

### Comment 2.4 — FastPlateOCR provenance and possible data overlap
**Accept.**

- **Manuscript:** new subsection §3.3 *Recognition backends*, describing
  `cct-s-v2-global-model` — architecture, training corpus as documented by the authors,
  licence, and public source — alongside the three general-purpose OCR baselines, with a new
  `literature.bib` entry.
- **Contamination argument (strong and truthful):** SLP was newly collected for this study and
  has never been published, so it cannot appear in any pretraining corpus. For UC3M-LP and
  OpenALPR-EU we report what the model card documents and note that overlap cannot be excluded
  by inspection alone.
- **Flag:** I will quote the architecture and training-data description **from the upstream
  repository only**, never reconstructed from memory. Provenance we cannot verify will be
  labelled as undocumented rather than guessed.
- Add one sentence positioning FastPlateOCR against LPRNet/CLPR-class recognizers as the
  reviewer asks.
- **Evidence:** `license_plate_ocr_models.csv`, upstream project documentation.

### Comment 2.5 — GLM-OCR is not a general VLM
**Accept.** Adopt the reviewer's second option (relabel rather than remove), so no results are lost.

- **Manuscript:** introduce a *specialised text-recognition baseline* category. Concretely:
  Tables 2 and 3 get a labelled row group or a footnote marking GLM-OCR; the Abstract's
  "six locally hosted open-weight VLMs" becomes "five general-purpose VLMs and one
  text-recognition-specialised multimodal model"; §4.1, §4.2 and the Conclusion follow.
- **Flag:** the count "six VLMs" appears in the Abstract, Introduction, §4 and the Conclusion —
  every occurrence must change together, in blue.
- **Evidence:** none needed.

### Comment 2.6 — Why is Strict lower than EM?
**Accept.** Answered by the §4.1 protocol subsection from 1.4, plus a direct explanation.

- **The actual reason, to be stated explicitly:** Strict and EM have **different denominators
  and different requirements**. Strict is computed over all 410 images and additionally
  requires a correct plate count; EM is computed over only the 350 images that contain
  readable text and ignores counting. A pipeline that reads text well but miscounts therefore
  scores lower on Strict (YOLO11x + FastPlateOCR: 49.02 vs. 57.71), while a pipeline that
  reads almost nothing but counts correctly scores *higher* on Strict than on EM
  (YOLO11x + Tesseract 5: 8.05 vs. 0.57 — the 60 no-readable-text images can satisfy Strict
  through the count alone). Include exactly this worked contrast; it is the clearest possible
  demonstration that the two metrics are not nested.
- Add a one-line statement of the Strict / EM / CA relationship to the Table 2 notes.
- **Evidence:** `src/evaluator.py`, `table2_mean_sd.csv`.

### Comment 2.7 — Failure modes on the 140 multi-plate images
**Accept.** Same machinery as 1.3, restricted to the multi-plate subset.

- **Manuscript:** new inline table in §4.1 + one paragraph, categorising failures for both
  YOLO11x + FastPlateOCR and Qwen3-VL: missed plates (under-count), hallucinated plates
  (over-count), correct count with transcription errors, and malformed/merged output
  (parse failures and plate merging, both detectable in the stored raw VLM output).
- Ordering confusion is **not** a failure mode under our protocol — matching is
  order-independent (see 1.4) — and saying so answers part of the reviewer's question directly.
- **Evidence:** `raw_output` and `plates` fields in the stored per-image VLM results;
  detections + per-crop OCR text for the pipeline. No re-inference.

### Comment 2.8 — Zero-shot vs. fine-tuned count accuracy on UC3M-LP
**Accept.** Here the premise contains a misreading we should correct politely, while still
fixing the presentation that caused it.

- **Fact:** the 88.10 % in Table 3 **is** the zero-shot original checkpoint, not a fine-tuned
  model — it is the same value as the `N = 0` row of the budget table. The Qwen3-VL comparison
  in Table 3 is therefore already zero-shot vs. zero-shot.
- **Manuscript:** implement the reviewer's option (a) anyway, since the ambiguity is ours —
  add an explicit footnote to Table 3 ("YOLO11x denotes the original pretrained checkpoint;
  no UC3M-LP fine-tuning"), and add one sentence in §5 reporting **both** figures against the
  zero-shot VLM: 88.10 % zero-shot → 91.65 % at the full 1,422-image budget, vs. 95.29 % for
  zero-shot Qwen3-VL.
- **Tone:** thank the reviewer for catching the ambiguity; do not say the comment is wrong.
- **Evidence:** Tables 3 and 4 as they stand. No new run.

### Comment 2.9 — "YOLO-OCR" in the title over-generalises
**Accept.** You asked for near-identical title options:

1. **YOLO-OCR *Pipelines* vs. Vision–Language Models under Limited Data Availability:
   A Car-Plate Recognition Case Study** — one word added; the plural signals that four OCR
   backends were compared and that the result is backend-dependent. *Recommended.*
2. **YOLO11x-FastPlateOCR vs. Vision–Language Models under Limited Data Availability:
   A Car-Plate Recognition Case Study** — most literal compliance, narrower scope.
3. Keep the title unchanged and add the scoping clause only.

- **Manuscript, in all three cases:** add a clause to the Abstract and to the first Results
  paragraph defining YOLO-OCR as the YOLO11x + FastPlateOCR configuration, and stating that
  the other three backends were evaluated and performed substantially worse — backend choice
  being one of the paper's findings, not an omission.

### Comment 2.10 — AI-use statement
**Accept.** The reviewer approves; strengthen it anyway.

- **Manuscript:** extend the Acknowledgments sentence to state that all scientific content,
  experimental design, analyses, and conclusions were produced by the authors, and that the
  tools were used solely for language editing.

### Comment 2.11 — "ChatGPT 5.6" does not exist
**Accept.**

- **NEEDS INPUT:** which model did you actually use? I will not guess a version number.
  Options: name the exact model you used, or drop the version entirely —
  "ChatGPT (OpenAI)" — which is the safest and is accepted by MDPI.

---

## Cross-cutting items

1. **Summary of Changes is boilerplate from a different paper.** Paragraphs 8–13 of the
   response letter describe kernel fusion, T4/A100 GPUs and FP16 arithmetic — none of which
   belongs to this manuscript. It must be rewritten to list the actual round-1 revisions
   before submission.
2. **Table/figure renumbering.** Inline placement shifts existing numbers; the response letter
   will open with an old→new mapping line so reviewers can navigate.
3. **New analyses needed** (scripts only, no model re-execution unless marked):
   SLP error typology (1.3, 1.5, 2.7) · MPC failure decomposition (1.7) ·
   count-error decomposition (2.3) · SLP localisation scoring (2.1, once labels are supplied).
4. **New runs requested:** 3 seeds × 4 budgets for 2.2; optionally 10× the prompt ablation for 1.2.
5. **Compilation:** the manuscript cannot be built in this repo (`Definitions/` and `figures/`
   are absent). Compile on Overleaf with the MDPI template before resubmission.
