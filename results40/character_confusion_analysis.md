# Character Confusion and Ground-Truth Audit

## Scope

This audit compares the filename-derived ground truth with the four saved
model predictions in `raw_results.json`.

The visual review covered:

- every plate prediction that was one edit away from ground truth; and
- every readable ground-truth registration in the 40-image sample that no
  model recognized exactly.

Multi-plate predictions were paired with ground-truth plates using the global
assignment with the lowest total per-plate Character Error Rate.

## Likely ground-truth errors

| Current filename | Current label | Suggested label | Visual finding |
|---|---|---|---|
| `BG1551KS_BG817FA.png` | `BG817FA` | `BG817FN` | The left vehicle appears to end in `FN`; several models also read `FN`. |
| `BG935GM_.png` | `BG935GM` | `BG935HM` | The readable vehicle appears to show `BG935HM`, matching Qwen's prediction. |

These corrections are proposed only. The source filenames and official
evaluation have not been changed.

If both corrections are accepted, `qwen3-vl:8b-instruct` changes from 20/40
to 21/40 good outputs, from 18/34 to 20/34 text-exact images, and from 25/43
to 27/43 exactly recognized readable plates.

## Validated single-substitution confusions

The table excludes the proposed `A -> N` and `G -> H` ground-truth corrections.
Only predictions differing by exactly one substitution are counted.

| Expected | Predicted | Occurrences | Main examples |
|---|---:|---:|---|
| `0` | `3` | 6 | `BG1000UH -> BG1300UH`, `RU102TM -> RU132TM`, `PA107LT -> PA137LT` |
| `0` | `8` | 4 | `RU102TM -> RU182TM`, `BG1043KF -> BG1843KF`, `SU209VP -> SU289VP` |
| `0` | `9` | 4 | `RU102TM -> RU192TM`, `BG1043KF -> BG1943KF` |
| `I` | `1` | 3 | `BG1985IV -> BG19851V`, `KS185IH -> KS1851H`, `BGAIF38 -> BGA1F38` |
| `O` | `0` | 2 | `BG2233SO -> BG2233S0` |
| `2` | `4` | 1 | `BG1232EF -> BG1234EF` |
| `5` | `S` | 1 | `BG1551KS -> BG15S1KS` |
| `I` | `L` | 1 | `BG1179SI -> BG1179SL` |
| `O` | `D` | 1 | `LO04109 -> LD04109` |

The digit `0` is the dominant problem: it accounts for 14 of the 23 validated
single-substitution errors (60.9%). The next clearest cross-type confusions are
`I -> 1` and `O -> 0`.

`qwen3.5:latest` produced all four `0 -> 9` occurrences. Three are different
images of the same `RU102TM` plate, so they demonstrate repeatability under
different views but are not four independent vehicles.

## One-edit insertions

Four additional predictions were one inserted character away:

| Model | Expected | Predicted | Inserted character |
|---|---|---|---|
| `gemma3:4b` | `PA107LT` | `PA1107LT` | `1` |
| `qwen3-vl:8b-instruct` | `BG22878TX` | `BGS22878TX` | `S` |
| `qwen3-vl:8b-instruct` | `BG2654CM` | `BGV2654CM` | `V` |
| `qwen3.5:latest` | `BG1043KF` | `BGU1043KF` | `U` |

After excluding the two likely ground-truth errors, 27 of 97 non-exact
readable-plate results are only one edit away from correct.

## Research reporting recommendation

Report both raw occurrences and unique plate/vehicle groups. Repeated photos
of the same registration are useful for robustness analysis, but treating
them as statistically independent observations would make confidence
intervals too narrow.
