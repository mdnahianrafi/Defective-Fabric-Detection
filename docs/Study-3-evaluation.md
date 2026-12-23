# Study 3 results after the resumed RF-DETR Nano run

The main comparison uses one baseline and one diverse run per detector at seed 20261213. Each used 597 training photos and 50 epochs. The second condition replaced 15 clean lattice images with printed images. Two additional YOLO26n pairs measure sensitivity to training variation. Ten of 18 planned runs finished. The earlier nine-run report remains in the historical archive.

## Results at a cutoff of 0.25

| Detector | Correct photos out of 28 | False alarms out of 18 | Localized photos out of 10 | Matched stains out of 20 |
|---|---|---|---|---|
| YOLO26n | 21 to 23 | 4 to 2 | 7 to 7 | 9 to 10 |
| Faster R-CNN | 22 to 26 | 5 to 1 | 9 to 9 | 16 to 17 |
| RF-DETR Nano | 25 to 28 | 3 to 0 | 10 to 10 | 18 to 19 |

The diverse RF-DETR run missed a stain on P04 and flagged three of 11 clean printed Liu photographs. The other 11 clean lattice photos had no alarms. Pathirana photo accuracy of 28/28 has an exact 95% interval of 87.7% to 100% under photo independence. The previously inspected photographs cannot establish performance on independent specimens. The extra YOLO26n pairs had 25 to 23 and 22 to 23 correct, with matched stain counts of 12 to 7 and 11 to 9.

Across separately calibrated thresholds the respective false-alarm counts changed from 12 to 17, 7 to 8 and 2 to 0. At 0.25, the three unadjusted two-sided exact paired tests on clean photographs gave p values of 0.500, 0.125 and 0.250.

## Verification

The RF-DETR Nano diverse receipt matched the original study bundle identifier and the hashes of last.ckpt, metrics.json and predictions.json. The final checkpoint reports zero-based epoch 49 and step 7500. The logs cover epochs 0 through 49. From the repository root run python analysis/replay.py to check the prediction and metric files against the receipts and recompute all ten results. The input photographs and checkpoint files are excluded. See evidence/study3 for the numerical evidence and verification.csv for recorded checkpoint digests.
