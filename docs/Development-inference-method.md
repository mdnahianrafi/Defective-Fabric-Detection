# Frozen inference method and journal experiment start

## Decision after the development comparison

Freeze YOLO26n inference for the Experiment A reference at full photo, 640 px, confidence 0.25 and at most 100 predictions. Use one-to-one confidence-ordered matching with class-blind IoU >= 0.50, then report correct typing separately. Do not use tiling in this reference.

Compared against the same full-image predictions plus four 60%-width by 60%-height corner crops at 640 px and 0.25. Adjacent crops overlap by about one-third of their own width or height. Mapped boxes back to the photo and suppressed same-class duplicates at IoU >= 0.50 in confidence order. All 39 image hashes and the checkpoint hash matched. The baseline reproduced saved counts.

| Measure | Full image | Full image plus tiles |
|---|---:|---:|
| Stained photos flagged | 26/33 | 26/33 |
| Clean-photo false alarms | 1/6 | 2/6 |
| Stain boxes located | 39/76 | 38/76 |
| Unmatched predictions | 10 | 38 |
| Median CPU inference per photo | 57.0 ms | 275.4 ms |

W062 gained reference box 1, about 52 px in square-root area at 640. W169 and W207 each lost reference box 1, about 188 and 138 px respectively. W026 became an additional clean-photo false alarm. Timings are from one local CPU run after warmup, including prediction and tile merging and excluding file loading. See tiling_cases.csv and tiling_metrics.json. This decision covers the tested tile setup and development set.

## Journal experiment entry criteria

The goal is to tell whether a fabric photo shows a defect, find each defect, and name its type, while checking if apparent performance comes from dataset identity. Start with a data and protocol lock. The 39 Pathirana photos already informed development. Keep the 128-image reservation separate and preserve its current access rules. Establish eligibility before scoring any final set. Freeze training, validation and test membership by physical scene or family. Check cross-split exact and near duplicates. Inventory verified positives and negatives per source and type. Mark unsupported types and do not include them in multiclass claims. Keep all 30 disputed labels flagged and preserve the Experiment A archive. If a separate verified-label training manifest is later approved, version it explicitly.

Use the same split, annotation rules and scoring protocol for each model. Include within-source positive and negative controls and a source-only comparison where evaluable. Keep native source-specific tests separate from pooled summaries. For image decisions report sensitivity, specificity, balanced accuracy and denominators. For boxes report localization recall and precision, AP where supported, and correctly localized and typed boxes over all reference boxes. Report per-type support, results and uncertainty. Freeze decision rules on development data before final scoring. Run the predeclared YOLO26n reference first, then decide whether resources allow matched Faster R-CNN and RF-DETR Nano runs. Keep any model-specific thresholds selected on validation data.

A final experiment needs independent source and type coverage and documented split eligibility. No final fit or protected test scoring was executed here.
