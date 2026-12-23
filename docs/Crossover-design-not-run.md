# Proposed fabric defect detection methodology

Draft for review. The Islam feasibility screen yielded 40 provisional challenge families. The 128-image evaluation reference set is a separate, existing reservation. See the [audit report](AUDIT_PROGRESS_REPORT.md) and [evaluation split verification](evaluation_lock/SPLIT_VERIFICATION.md).

## Four-dataset scope

The [local inventory](../step1/STATUS.md) covers 5,928 images: Islam 2,468, Pathirana 458 (390 stain-folder and 68 clean-folder), AITEX 106, and Liu/FID 2,896 (2,128 lattice and 768 printed). These are inventory counts. The AITEX benchmark also draws on separately staged source-clean strips. The paired experiment uses Islam. The practical evaluation asks how frequently the detectors miss covered defects and raise alarms on clean images.

## Research question and contribution

Measure how much exposure to an archive variant of the same underlying scene changes broken-button localization. The archive audit found that 39 of 103 original Islam test images had a provisional family relative in training. Only 3 of those 39 were annotated as broken buttons, compared with 33 of the other 64. This case-mix imbalance motivates scoring the same challenge images under both training conditions. The experiment estimates the effect under our specified resampling procedure. It gives no estimate of the effect on the published result or of exposure to independently photographed garments.

## Primary experiment — does a related training image change localization?

1. **Prepare the two image roles.** For each of the [40 provisional Islam families](islam_pair_feasibility/provisional_40_pairs.csv), designate one challenge photo for scoring only and one relative eligible for training. Screen the eligible development pool for overlooked relatives. Remove every known member of these families from the shared training images and validation. Preserve the existing benchmark exclusions. Record a balanced random assignment to groups A and B of 20, considering reference box size and box count. Reuse this assignment across seeds and architectures.
2. **Train two models per architecture and seed.** Initialize A and B separately from identical pretrained weights, including matched initialization of any new detection head. Each model receives one training run. From the first update, A's training pool is the shared images plus the 20 designated A relatives. B's is the same shared images plus the 20 B relatives. Match seeds, sampling rules, augmentation policy, optimizer settings and update counts within each pair. Select checkpoints on disjoint validation data using the same rule.
3. **Score by exposure status.** Both models predict the same 40 challenge photos. For a Group A photo, Model A is exposed and Model B is unexposed. Reverse these roles for Group B. A hit requires the highest-scoring broken-button box to match a valid reference at IoU ≥ 0.50. A missing prediction counts as a miss. Report four family counts per seed: both hit, exposed only, unexposed only, and both miss. The effect in percentage points is 100 × (exposed-only hits − unexposed-only hits) / number of scored families. Report direction-specific counts for the two assignment groups, individual missed boxes, and family-level uncertainty conditional on the fitted models. If the final family count falls below 40, show the revised denominator and interpret the result as exploratory.
4. **Prioritize runs by research role.** Pilot YOLO26n on development data first. The proposed primary budget is three matched seed pairs (six fits). Average the three paired effects and show their individual values. If the development pilot budget allows, repeat the design with one matched seed pair each for Faster R-CNN with ResNet-50-FPN v2 and RF-DETR Nano with its DINOv2 ViT backbone. That is ten planned fits if both supporting models run, excluding pilots and the secondary benchmark. Decide their inclusion using runtime and memory before viewing challenge results. A supporting effect with the same nonzero sign as the primary mean counts as directional agreement. Report its magnitude and uncertainty, including zero or opposite-direction results. One supporting seed pair leaves training-seed variability unmeasured for that architecture.

## Secondary descriptive benchmark

Use grouped, source-specific development data to fit benchmark models. Select checkpoints and applicable operating thresholds on validation data only. Score the reserved cohorts separately and show raw counts with each rate. The primary experiment above supplies the paper's exposure-effect estimate.

| Cohort | Role and outcomes |
|---|---|
| Islam | 22 positive images from 19 provisional families. Use YOLO26n as the reference. Any budgeted Faster R-CNN or RF-DETR Nano benchmark fits use the same grouped split and one predeclared seed. Describe their case-level successes and failures. Report family-weighted localization, missed boxes, and sensitivity to the source-aware amendments and cuff family. Clean-garment false alarms require verified clean garment controls. |
| AITEX | 35 mask-positive and 36 source-clean strips on fabric codes 00 and 02. Start with YOLO26n. Scan overlapping tiles across the full strip, project boxes back and merge duplicates. Report strip misses, false alarms and localization against masks, separately by fabric as well as pooled. |
| Pathirana | 11 reviewed stains and 24 reviewed clean images. Use YOLO26n for the stain arm only if the development inventory supports supervised localization and disjoint validation. Report missed stain images out of 11 and clean images triggering a stain alarm out of 24, using a validation-selected threshold. Report localization separately. Preserve the cohort if development labels are insufficient. |
| Liu/FID | Planned held-out clean-texture false-alarm evaluation. Select fresh lattice and printed groups, exclude earlier development reviews and their relatives, and verify clean status blind to predictions. Keep Liu outside model fitting and threshold selection. Apply each eligible fabric detector at its own frozen operating threshold. For each detector and texture type, report the number of clean images with at least one covered alarm divided by the number of verified clean images scored. The final denominator awaits review and is additional to the 128 reserved images. |
| Tears | Candidate label pending a verified evaluation cohort. |

Apply one ignore-region rule across images. Match valid boxes first and ignore unmatched predictions covering ignored regions by at least 50% of prediction area. Treat AP as descriptive. For AITEX, the proposed validation operating rule maximizes specificity subject to at least 80% positive-strip recall. Report when this target is infeasible. Islam et al. provides YOLOv8 context and Sun and Liang provides a patch-based AITEX reference. Head-to-head claims need matched reruns on our protocol. [Islam et al.](https://doi.org/10.1145/3723178.3723303) · [Sun and Liang](https://link.springer.com/article/10.1007/s44163-026-02553-w)

## Workflow diagram

```mermaid
flowchart TD
    INV["5,928 local images inventoried · four datasets"]
    IS["Islam · 2,468"]
    INV --> IS
    IS --> F
    subgraph MAIN["Primary · Paired exposure experiment on Islam broken buttons"]
    direction TB
    F["40 provisional families<br/>Designate a scoring photo and a relative per family<br/>Randomly assign two balanced groups of 20"]
    G["Remove all known members and relatives of the 40 families<br/>from shared training and validation"]
    T["One run per model from identical pretrained weights<br/>Matched seeds, shared images, and equal updates<br/>From the start, A adds the 20 A relatives and B adds the 20 B relatives"]
    Q["40 reserved scoring photos<br/>One per family"]
    S["Score both models on each photo<br/>Each family is exposed in one model and unexposed in the other"]
    R["Estimate exposed minus unexposed localization success<br/>Report the paired effect and uncertainty within each architecture"]
    F --> G --> T --> S --> R
    Q --> S
    end
    subgraph BENCH["Secondary · Descriptive benchmark"]
    P["Pathirana · 458 local images<br/>11 stains and 24 clean for misses and false alarms"]
    A["AITEX · 106 local strips<br/>35 mask-positive and 36 source-clean for misses and false alarms"]
    L["Liu/FID · 2,896 textures<br/>Fresh verified-clean lattice and printed images for false alarms"]
    V["Score each eligible detector at its validation-selected threshold"]
    P --> V
    A --> V
    L --> V
    end
    style BENCH stroke-dasharray: 6 4
    INV --> P
    INV --> A
    INV --> L
```

**Figure caption.** YOLO26n supplies the primary estimate. Faster R-CNN and RF-DETR Nano are pilot-dependent supporting checks of the same exposure contrast. Benchmark model and cohort eligibility appear in the table above. [PNG review copy](PROPOSED_WORKFLOW.png)

## Before training

1. Review this draft and confirm the primary metric, operating rule and run budget. Pin checkpoints, software versions, per-model input sizes and tile geometry.
2. Build challenge, training and validation manifests. Check exact hashes, provisional groups, suspicious cross-family links, capture-series guards, split-by-class support and AITEX fabric exclusions. Inventory Pathirana training boxes and validation controls. Define the fresh Liu sampling frame and verify clean references before predictions.
3. Verify the scorer on development examples, including duplicates, ignored regions, empty predictions, clean-strip alarms and tile-boundary cases. Check full-strip coverage and coordinate restoration.
4. After review, record the approved protocol and its hash. The first training run should be a short development-only pilot to verify memory and runtime before committing to the full run matrix.
