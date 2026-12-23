# Experiment A · 16 December 2026

The user supplied Experiment_A_50_epochs_results.zip from D:\suits. Preserved here with SHA-256 5c36ededbb4216c830054c9ae98e274dd0376cf21c2b681fc87438b2cda972d2. Run python audit.py to reproduce cases.csv. ZIP CRC passed, epoch marker and sequential history 1–50 confirmed, CSV and 821M dataset hashes matched. No shared image SHA-256 or component ID between 1,111 training and 39 held images. The export excludes weights, so the .pt digest was not independently checked and inference was not repeated.

YOLO26n, seed 20261213, AdamW, batch 4, 640 px, fixed 50 epochs. Logged time 2,284.36 seconds. Training box loss 2.2893 to 0.44665, classification loss 20.3486 to 0.22559. The notebook uses the training list for internal validation. CSV mAP50 of 0.98021 cannot measure generalization. No independent validation curve for diagnosing overfitting.

## Pathirana held-out development test

At confidence 0.25, 26 TP, 7 FN, 5 TN, 1 FP. Accuracy 79.49%, balanced accuracy 81.06%, precision 96.30%, recall 78.79%, specificity 83.33%, F1 86.67%. Always predicting defective gives 84.62% accuracy and 50% balanced accuracy. One negative changes specificity by 16.67 percentage points.

One-to-one confidence-ordered matching at IoU >= 0.50 yielded 39 matches from 49 predictions and 76 annotations. Precision 79.59%, recall 51.32%. All matches correctly typed, but all ground-truth boxes were visible stains. No evidence here for the other seven types. Of 33 positive photos, 11 had every annotation matched, 12 had partial coverage, 3 had predictions with zero matches (W008, W121, W160), and 7 had no predictions (W014, W039, W060, W085, W158, W182, W186). W030 was the only negative flagged.

Review these cases and missed boxes before deciding on Liu negatives. Six negatives give weak evidence for false alarms. Preserve the separate benchmark. Source bias, Islam specificity, 651 provisional training labels and independent multiclass evaluation remain unresolved. No additional training or benchmark scoring.
