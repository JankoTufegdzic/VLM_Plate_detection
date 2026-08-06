# Paper framing for the incremental-subset case study

## Defensible framing

These experiments compare frozen, pretrained systems when only a limited
number of locally labeled evaluation cases is available. They show how metric
estimates, uncertainty, and model rankings behave as the labeled evaluation
cohort grows.

A defensible claim is:

> We study whether frozen VLMs can serve as end-to-end alternatives to a
> pretrained detector-plus-OCR pipeline when task-specific training is not
> performed and only a small labeled validation cohort is available.

Do not describe these plots as training-data learning curves. Neither the VLMs
nor YOLO11x/FastPlateOCR were retrained at the simulated subset sizes. A claim
about learning from limited training data would require controlled retraining
or fine-tuning at every training-set size.

## Simulation design

- 100 random repeats per dataset.
- One shuffled image order per dataset and repeat.
- Growing prefixes of that order, so subsets are strictly nested.
- Serbian sizes: 50, 100, 150, 200, 250, 300, 350, 400, 410.
- OpenALPR-EU and UC3M-LP sizes use the same exact Serbian fractions.
- Every repeat compares methods on identical images, enabling paired
  VLM-minus-classical differences.
- Reported intervals are Monte Carlo intervals across random subsets, not
  confidence intervals for generalization to an unseen target population.

## Main observations

At the smallest Serbian subset (n=50), YOLO11x+FastPlateOCR has a mean good
output rate of 49.32%, versus 40.64% for the strongest VLM result
(Qwen3-VL 8B, one-stage). The paired difference is -8.68 percentage points
for the VLM (95% Monte Carlo interval -9.96 to -7.40). The VLM nevertheless
has higher plate-count accuracy (80.88% versus 71.80%), while the classical
pipeline has substantially higher exact-text accuracy (57.72% versus 39.87%).
This dataset does not support a blanket VLM-replacement claim.

At the smallest OpenALPR-EU subset (n=13), the strongest VLM good-output mean
is 87.00%, versus 86.08% for the classical pipeline. The paired advantage is
only +0.92 percentage points and its interval crosses zero (-0.40 to +2.25),
so the small-cohort result is inconclusive. On the full dataset, the strongest
VLM good-output rate is 87.04% versus 85.19%, while the classical pipeline
retains slightly higher exact-text accuracy (92.59% versus 91.67%).

At the smallest UC3M-LP subset (n=48), Qwen3-VL 8B one-stage reaches 95.94%
known-character recall versus 88.40% for YOLO11x+FastPlateOCR. The paired
difference is +7.54 percentage points (95% Monte Carlo interval +6.82 to
+8.26), with a 100% VLM win rate across repeats. VLM plate-count accuracy is
also higher (95.60% versus 87.62%). However, every UC3M registration is GDPR
masked, so full-string exact accuracy is unavailable. VLM outputs also contain
no localization boxes, whereas the classical pipeline has AP50=83.87%.

## Recommended conclusion

The results support a conditional conclusion: frozen VLMs can remove the need
to assemble and integrate separate detector and OCR components, and on some
domains they equal or exceed that classical pipeline even when conclusions are
estimated from small labeled cohorts. The advantage is task- and
metric-dependent. The Serbian results favor the classical pipeline for exact
text, UC3M favors Qwen3-VL for known-character recall and count accuracy, and
OpenALPR differences are mixed. Classical detection remains necessary when
explicit plate localization is an output requirement.

Model selection should be prespecified or performed on an independent
development set. Selecting the best VLM separately at every subset size is
optimistic; the supplied paired-results file therefore retains every VLM and
method rather than only the winner.
