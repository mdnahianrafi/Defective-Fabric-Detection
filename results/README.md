# Main results

- model_comparison.json contains the six paired baseline and diverse results for seed 20261213 at cutoff 0.25.
- additional_yolo_runs.json contains the four additional YOLO26n results at the same cutoff.
- auroc_sensitivity.json contains the AUROC bootstrap intervals, paired differences and decisions at balanced-accuracy calibration cutoffs.
- external_evaluation.json summarizes baseline alerts on 164 external images per detector. Only BDFD9 has scored localization and class matches. Null means unavailable.
- alarm_counts.json separates calibration, evaluation, Liu texture checks and external groups. These rows overlap the other summaries and should not be pooled.

Accuracy, recall and other rates are fractions from 0 to 1. The main evaluation covers 10 stained and 18 clean development photos. The printed and lattice fields count alerts among 11 clean Liu photos each. The external check does not establish garment independence. Per-photo predictions are in evidence/study3 and evidence/external.

## Post hoc comparison

paired_external.json contains six shared-seed runs. Regenerate it with analysis/compare_external.py. Each model and condition includes separate source and subgroup summaries. The external group contains 104 labeled positives and 60 negatives, including 20 ISL-Knit empty files treated as negative. Without empty labels excludes these 20. Combined adds only the 28 Pathirana development photos to External. Groups overlap. Never sum these summaries.

A positive decision requires any box scoring at least 0.25. False boxes per negative counts every such box on a negative photograph. Corrected and regressed count changes relative to the same baseline photographs. ROC pairs give false and true positive rates, respectively. Null metrics and empty curves indicate unavailable estimates. For BDFD9, localized requires IoU of at least 0.50 and typed also requires the correct mapped class. AP for each class ranks its predictions over all 44 photos. mAP is the unweighted mean over hole and visible stain (oil spot) only. Pathirana AP covers stains only. AP5095 averages thresholds from 0.50 through 0.95 in steps of 0.05. These are capped exports, with no full eight-class benchmark.

## Table 12 CPU profile
From the repository root run `python analysis/cpu_profile.py inputs-study3-597.zip "CPU name"` with the study archive and the three baseline checkpoints configured for demo/app.py. Supply the actual processor name. The command overwrites results/cpu_profile.json with local versions, threads, raw timings and percentiles. Preserve the reference file before rerunning.
