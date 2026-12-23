# Main results

- model_comparison.json contains the six paired baseline and diverse results for seed 20261213 at cutoff 0.25.
- additional_yolo_runs.json contains the four additional YOLO26n results at the same cutoff.
- auroc_sensitivity.json contains the AUROC bootstrap intervals, paired differences and decisions at balanced-accuracy calibration cutoffs.
- external_evaluation.json summarizes baseline alerts on 164 external images per detector. Only BDFD9 has scored localization and class matches. Null means unavailable.
- alarm_counts.json separates calibration, evaluation, Liu texture checks and external groups. These rows overlap the other summaries and should not be pooled.

Accuracy, recall and other rates are fractions from 0 to 1. The main evaluation covers 10 stained and 18 clean development photos. The printed and lattice fields count alerts among 11 clean Liu photos each. The external check does not establish garment independence. Per-photo predictions are in evidence/study3 and evidence/external.
