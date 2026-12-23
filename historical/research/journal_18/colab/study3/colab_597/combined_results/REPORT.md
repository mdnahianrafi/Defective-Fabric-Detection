# Study 3 · Evaluation of the 19 December Colab export

The baseline RF-DETR Nano run localized all ten stained Pathirana photos. Faster R-CNN trained with diverse clean photos produced the fewest false alarms among the five runs at the common seed and cutoff. The advantage depended on the threshold and source. Evidence for a general benefit from diverse clean exposure remains inconclusive.

## What was verified

The two ZIPs ending in 20261219T103417Z-1-001 and -002 contained 71 files. The second part contributes RF-DETR checkpoint_49.ckpt. Nine of the planned 18 runs are complete. All nine completion records matched the original input digest, run ID and hashes for weights, predictions and metrics. Each final weight file was distinct. The six YOLO logs cover epochs 1–50. Both Faster R-CNN last.pt files contain epoch 50. RF-DETR logs cover epochs 0–49 and both full checkpoints show epoch 49. Both Faster R-CNN previous.pt files contain epoch 1. Preserve the verified last.pt files. The baseline has a resume record. The export cannot reconstruct a complete Faster R-CNN loss trajectory.

The 692 input files matched their manifest digests. Training, calibration, Pathirana evaluation and Liu stress panels had zero pairwise overlap by SHA-256, group or component in the manifest. Historical reuse still makes this development evidence. Each arm had 597 fitting images (356 Islam, 209 Pathirana, 32 Liu), including 582 common images and 15 arm-specific Liu images. The swap changes both texture and photo identity. The separate calibration panel contained 20 stained and 10 clean Pathirana photos.

All 80 scoring rows per run passed coverage, class, coordinate and score validation. Replaying the local scorer reproduced every stored metric. A separate count from the raw predictions confirmed the photo confusion counts at 0.25. Verification used saved predictions without repeating neural network inference. Checkpoint epochs were read from metadata without loading model objects.

## Shared seed 20261213 at 0.25

The Pathirana panel has 18 clean photos, 10 stained photos and 20 stain boxes. A photo is flagged if any defect score reaches the cutoff. Localization requires IoU ≥ 0.50. Box counts use one-to-one matching. Precision and F1 below refer to the defective photo verdict.

| Model and arm | TP / FP / TN / FN | Accuracy | Precision | Recall | F1 | Localized /10 | Matched /20 | Photo AUROC | Stain AP50 | Stain AP50–95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26n baseline | 7 / 4 / 14 / 3 | 75.0% | 63.6% | 70% | .667 | 7 | 9 | .744 | .394 | .183 |
| YOLO26n diverse | 7 / 2 / 16 / 3 | 82.1% | 77.8% | 70% | .737 | 7 | 10 | .822 | .376 | .142 |
| Faster R-CNN baseline | 9 / 5 / 13 / 1 | 78.6% | 64.3% | 90% | .750 | 9 | 16 | .956 | .752 | .365 |
| Faster R-CNN diverse | 9 / 1 / 17 / 1 | 92.9% | 90.0% | 90% | .900 | 9 | 17 | .967 | .778 | .351 |
| RF-DETR Nano baseline | 10 / 3 / 15 / 0 | 89.3% | 76.9% | 100% | .870 | 10 | 18 | .939 | .862 | .403 |

AUROC and supplemental AP summarize ranked scores across cutoffs. The common 0.25 threshold can represent different operating points across detectors. Single-seed comparisons describe the fitted systems, including their training recipes.

## Which errors changed

Faster R-CNN corrected P21, P22, P23 and P27 with zero new Pathirana alarms. P12 remained a false alarm. Both runs missed P07. The diverse run recovered one additional box on P16. The false-alarm difference is 22.2 percentage points. With only four discordant clean photos, an exploratory two-sided exact McNemar test gives p = 0.125. The exact 95% interval for 1/18 is 0.14–27.3%. On Liu the printed alarms stayed at 3/11 and lattice alarms rose from 0/11 to 1/11.

RF-DETR flagged P12, P22 and P28 in error. It matched 18 of 20 references with 23 predicted boxes. Its 10/10 photo recall has a 95% exact interval of 69.2–100%. On Liu it flagged 4/11 printed and 0/11 lattice photos. RF-DETR has one baseline and no paired exposure estimate.

Across YOLO seeds 20261213, 20261214 and 20261215, the mean false-alarm rate moved from 12.96% to 11.11%, mean recall held at 70%, and localized recall fell from 70% to 60%. Mean box recall fell from 53.3% to 43.3%. The loss of three localized photos on seed 20261214 drove the photo-level change. Seeds reuse the same evaluation photos.

## Sensitivity and journal interpretation

Using each validation-selected cutoff targeting 90% recall, Faster R-CNN baseline flagged 7/18 clean photos at 0.1459 and diverse flagged 8/18 at 0.0081. Both localized 9/10. At fixed 0.40, diverse lost P24 while baseline retained it. RF-DETR at its validation cutoff of 0.6669 flagged 2/18 clean and localized 10/10, matching 17/20 boxes. YOLO baseline at 0.0218 flagged 12/18 and localized 7/10 for the common seed.

Report the three-seed YOLO comparison and the single-seed supporting comparisons with the compute constraint. The panel supports stain localization and clean-photo error analysis. Broader class and independent generalization claims require fresh evidence. Study 2's proposed crossover remained infeasible in the recorded family review. The completed work supports an audit and exploratory detection paper.

## Reproduction

Run python analyze.py from this directory with the two original ZIPs in the study3 directory and inputs.zip in colab_597. The script produces [metrics with exact photo intervals](metrics.csv), [per-photo results](photos.csv) and [verified hashes](verification.csv). Photo matches are populated for Pathirana panel rows. The additional input image hash checks, split-overlap checks and independent verdict counts were performed during review.
