# Common training data and independent test planning · 17 December 2026

[Reproduce](capacity.py) with python -B research/step8/independence_audit/capacity.py. [Counts by class](training_counts.csv) · [Training review ledger](training_review.csv) · [Power scenarios](paired_power.csv) · [Historical exposure](REPORT.md).

## Inventory

The original folder has 5,822 JPG and 106 PNG files. Seven repeated Liu file hashes reduce 5,928 paths to 5,921 distinct byte hashes. A separate F drive AITEX clean staging folder has 141 PNGs. The existing inventory excludes one noncanonical name (0018_00_01.png), leaving 140. Thus 6,061 counts distinct eligible inventory hashes across both locations, not training permissions or scenes. The 128 reserved references overlap this total.

|Source|Distinct|B package fit|Pilot checks|Outside both|
|---|---:|---:|---:|---:|
|Islam|2468|912|0|1556|
|Pathirana|458|199|39|220|
|Liu|2889|32|23|2834|
|AITEX all|246|0|0|246|
|Total|6061|1143|62|4856|

The earlier ledger assigns the remaining 1,556 Islam photos to prior decisions/conflicts (637), paired reserve (314), protected (251), group/exposure hold (189), pilot validation (117), inconsistent groups (23), excluded siblings (16), missing boxes (8) or evaluation (1). Of 220 Pathirana images, 104 lack instance labels, 66 are protected, 36 evaluation only, eight prior conflicts and six group/exposure holds. No automatic promotion. The 2,834 Liu include 199 separate controls and 2,604 preliminary screen survivors requiring clean verification and scene checks. Keep the controls out. AITEX has 38 mask-positive and 72 matched source-clean candidates for a separate strip protocol. They lack a validated common typed-box conversion. The remaining strips are outside that candidate pool.

## Shared training inputs

Checked each B package image SHA-256, header dimensions, PIL verification, positive box bounds and class mapping, empty backgrounds, exact held/control disjointness and recorded protected exclusions. All 1,143 pass these mechanical checks. YOLO26n, Faster R-CNN and RF-DETR Nano can share the underlying boxes and negative photos after model-specific formatting. No loaders, training or evaluation were run. All figures precede any new validation carve-out. Candidate counts are nested alternatives.

|Rule|Positive|Clean|Base|With 32 Liu|Base warning rows|
|---|---:|---:|---:|---:|---:|
|Reviewed without soft flags|153|41|194|226|0|
|Reviewed|195|58|253|285|59|
|Exclude 651 provisional|402|58|460|492|266|
|Exclude 30 disputed and 122 other photos in their units|901|58|959|991|761|
|Exclude disputed files alone|1023|58|1081|1113|881|

For planning start with 460, including 207 archive-only photos. Audit these and review flagged groups before final use. Only five positive classes remain, with just one tear. The 959 alternative includes 499 other provisional photos, covering three unresolved categories. A warning is not proof of leakage. Recheck groups against the actual validation and new test cohorts. None of these counts certifies full eight-class readiness. The 32 Liu are treatment data only. Matching total images for a diversity-only contrast would require 32 matched additional control negatives, still to qualify. Adding 32 versus zero tests the combined change in volume and composition.

## Independent test size

Use one preselected view per independent scene or garment, common to every detector and arm. Recruit clean and defective examples from overlapping sources and fabric strata. Freeze eligibility and annotate all visible defects blind before prediction. Avoid selection from prior model errors. The audited historical pools provide no verified project-naive cohort.

For each binary endpoint assume an absolute five percentage point A/B difference and discordance (fraction where arms disagree) of 10% on clean photos and 15% on defective photos. These are planning assumptions. For a fixed pair of predictors compute exact two-sided McNemar power by averaging conditional binomial rejection probabilities over a binomial number of discordant pairs. Conditional direction probability equals (1 + difference/discordance)/2. Target 90% marginal power, search in increments of 25, allow 10% unusable at recruitment.

|Claim plan|Usable clean|Usable defective|Recruit clean|Recruit defective|
|---|---:|---:|---:|---:|
|YOLO primary, both effects required, each at 0.05|450|675|500|750|
|Three architectures, both effects required per architecture, 0.05/3|550|850|612|945|
|Six separately reportable tests, 0.05/6|625|950|695|1056|

This is per-test power, not 90% probability of all findings together. The first row assumes a joint claim requiring both prespecified directions. Larger discordance increases the required sample. At 20% discordance a five-point change needs 875 usable per endpoint at 0.05. A ten-point change at that discordance needs 225. Testing preserved sensitivity requires a separate noninferiority margin and calculation. These numbers do not power localization, class-specific or texture subgroup claims, architecture interactions or averages over training seeds. Freeze the prediction rule per arm in advance. Recalculate for cluster dependence or seed-level inference. No minimum has been approved.
