# Data independence and exposure audit · 17 December 2026

**Decision** — No verified project-naive test cohort for the clean-diversity hypothesis in the audited pools. Historical classifier use does not by itself leak into a newly initialized YOLO or RF-DETR detector. A narrower model-specific held-out evaluation may still be possible. No training, inference, image selection, label edits or release of reserved data.

## Counts

5,928 local paths represent 5,921 byte-distinct images. Seven extra Liu copies collapse by SHA-256. The 140 canonical staged AITEX negatives bring the total to 6,061 distinct images. The 128 reserved references overlap these pools. Counts below use distinct hashes, not independent physical scenes.

|Pool|Distinct|B fit (includes A)|A/B assessed|Outside these two roles|Older V2 fit union|V2 scored|V1 train assignment only without V2 match|
|---|---:|---:|---:|---:|---:|---:|---:|
|Islam|2468|912|0|1556|1975|493|0|
|Pathirana|458|199|39|220|0|458|0|
|Liu|2889|32|23|2834|2311|578|0|
|AITEX local|106|0|0|106|67|38|1|
|AITEX staged clean|140|0|0|140|120|20|0|
|Total|6061|1143|62|4856|4473|1587|1|

A used 1,053 positive and 58 background images. B retained them and added 32 verified backgrounds. Neither 4,856 nor 6,061 is a training recommendation. Outside A/B includes pilot, review, exclusion and reservation roles. Qualification requires usable labels, scene separation, remaining validation data and the prescribed exposure conditions. If isolating diversity at equal image count, one possible design adds 32 matched lower-diversity clean controls to the common 1,111 versus 32 diverse clean images (1,143 per arm), conditional on eligibility and source matching. This would be a different contrast from adding 32 versus zero. No split approved.

## Exposure evidence

* All 458 Pathirana files have retrospective classifier predictions. The 199 separate Liu controls have 164 V2 training and 35 validation prediction matches. The 2,604 Liu survivors of a preliminary stored-hash screen (1,978 lattice and 626 printed) have 2,079 training and 525 prediction matches. They are unqualified for cleanliness. This screen uses the earlier fresh-unknown flag, exclusions, and 64-bit perceptual distance over 12 from all 102 B candidates. It cannot rule out crops or common scenes.
* The reserved panel has zero exact A/B matches and no recorded B fit group intersecting locked groups. Earlier V2 fit/scored counts are Islam broken buttons 20/2, Pathirana clean 0/24 and stain 0/11, AITEX positive 5/30 and clean 18/18. In total 43 fit and 85 scored. Stored Step 8.20 similarity edges flag 13 reserved entries against B fit groups (6 Islam, 5 Pathirana, 2 AITEX). These are warnings only. The screen has incomplete source coverage. Do not score this panel with pilot weights.
* The single unmatched V2 file 0100_025_08.png has a V1 training assignment. Assignment does not prove execution. There is no established unused clean and positive pair of cohorts. Prior predictions do not prove anyone selected images using them. Blind annotation alone would be permissible.
* Reproduce with python -B research/step8/independence_audit/audit.py. [Local paths and reserved extras](exposure.csv) and [staged clean](staged.csv) overlap by 36 staged references. Uses recorded hashes, V1 prepared manifest, V2 pilot_candidate manifests and all six runs' validation and two evaluation prediction ID sets under F:/fabricdetection/journal_source_repair_v2. No raw pixel rehash or inspection of predictions' values. V2 fit is the union of control and repair manifests. These were earlier classifiers, separate from the detectors.

## Study scope

The [original design](../../step7/PROPOSED_METHODOLOGY.md) compared related-image exposure for broken buttons. The A/B pilot motivates a separate clean-diversity question. The architecture plan included RF-DETR Nano with a DINOv2 ViT backbone as a supporting detector. No ViT pilot result here. A changed architecture does not reset researcher exposure.

For project-naive confirmation acquire prospectively sampled clean and defective scenes from comparable sources and fabric strata, group by roll/garment/session, freeze eligibility before inference, and annotate blind. Predefine the minimum meaningful paired false-alarm change and acceptable sensitivity loss. Size the clean and positive cohorts separately using paired discordance and group dependence before collection. No precise minimum follows from the pilot alone. A preregistered historical-data replication could instead report prior exposure and group exclusions explicitly.
