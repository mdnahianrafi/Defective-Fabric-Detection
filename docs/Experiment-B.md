# Experiment B provisional split

The 102 photo screen used deterministic SHA-256 ordering with seed 20261213. Fresh Liu contributed 20 training and 16 evaluation candidates per texture. Hashes, source records and all reserved hashes were checked. Each selected file has a distinct recorded group and file hash. Candidates excluded recorded A overlap and the 199 source-held controls. The reviewed controls remain in their prior role. Pathirana candidates excluded recorded A and reservation links, earlier pilot entries and holds. Previously assigned validation negatives are listed for development context only.

Compared candidates to other candidates, A Pathirana entries, Pathirana protected and reviewed-validation entries, and Liu controls and other previously screened exclusions using 63-bit grayscale DCT hashes with rotation and mirror variants. Minimum nearest distance was 12. This screen can miss crop and scene relationships. Visual comparison raised possible scene links B074/B075 and B085/B098, so all four remain on hold.

|Proposed role|Screen result|
|---|---|
|Liu training|35 provisionally clean, 17 lattice and 18 printed, 5 held|
|Liu independent false-alarm check|25 provisionally clean, 12 lattice and 13 printed, 7 held|
|Pathirana fresh positives|6 visible-stain candidates, 6 held, no adjudicated boxes|
|Pathirana fresh clean|0 eligible identified|
|Pathirana prior validation clean leads|18, development only|

All photos were screened from whole-image contact sheets. Visual acceptance means no clear defect seen at that scale. The selected Liu files are 420 x 570. Full-resolution and scene checks remain needed before calling the split verified. The six positive leads need native-resolution boxes and adjudication. Cross-source clean Liu and positive Pathirana cannot substitute for a same-source balanced panel. The earlier 39-photo panel remains a development outcome check.

Reproduce in order with python prepare.py, python near_check.py and python screen_decisions.py. Use screened_split.csv for candidate roles and Review.html for linked originals. Current training labels, prior roles, all 30 disputed archive cases and the protected benchmark remain intact. No manifest admitted for fitting and no training launched.

## Native-resolution follow-up

Inspected all 72 Liu photos without downsampling using the 12 native PNG panels, and verified each file digest and its 420 x 570 dimensions. 32 training candidates passed (17 lattice, 15 printed) and 23 new test candidates passed (11 lattice, 12 printed). Eight training and nine test photos remain held. Five additional holds at native resolution were B031, B039, B055, B056 and B065. Reasons and decisions are in [liu_native_review.csv](liu_native_review.csv). The 199 previously reviewed controls are separate from both cohorts. Visual clean means no target defect seen in the supplied pixels.

Inspected the six Pathirana stain leads and drafted 13 rectangles from large previews in original-pixel coordinates. All rectangles have positive area and fit the recorded frames. [Draft boxes and per-photo notes](pathirana_draft_boxes.csv) capture unresolved edges, faint secondary marks and grouping. The *_draft.png files show overlays. These are draft annotation hypotheses, not complete adjudicated localization references. No predictions were used.

Matched the full on-disk Pathirana defect_free folder against inventory: 68 files, 28 protected, 18 prior validation, 13 prior training, nine held. Of the nine, eight have recorded links and one (31.jpg) has a prior check_control hold without an explicit clean disposition. The fresh stain-folder leads B082 and B102 remain ambiguous under folds or lighting. No fresh clean Pathirana photo was qualified. Acquire fresh scene-documented Pathirana positives and negatives, or explicitly use a limited Liu specificity experiment and report Pathirana development separately. Final journal evaluation remains deferred. No fit, protected-image evaluation or edits to existing training labels.

## Experiment B local CPU run

User authorized reuse of existing Pathirana development annotations and requested CPU if possible. Started 50 epochs at 640 px, batch 4, same seed and pretrained checkpoint as A, with 32 added Liu negatives and all 1,111 original A training photos. At last live check epoch 1 had completed 12/286 batches. Early throughput roughly 1.3–1.4 seconds per batch suggests about 5–6 hours before overhead. No saved epoch verified yet. Local checkpoint helper writes to experiment_b_split/yolo_50_v1. Use only one active session.

Verified A on the same 23 fresh Liu clean photos, with 3/23 false alarms at 0.25. Preserve all 199 earlier Liu controls in their original role. Reuse the same 39 annotated Pathirana photos for a separate development comparison. B uses CPU while A used a T4 and fixed epochs give B eight additional batches per epoch. Treat these as comparison limitations. No final benchmark scoring.

## 16 December 2026 · Experiment B restarted after shutdown

The original CPU process was gone. Its CSV recorded epoch 1 at 421.925 seconds, but no checkpoint marker or last.pt was present. Restarted the same CPU recipe from verified pretrained weights at 22:16:37 Dhaka. Saw epoch 1/50 reach batch 2/286. [Live console log](step8/experiment_b_split/cpu_restart_20261216_221637.log). Checkpoint saving remains unverified.

## Experiment B CPU checkpoint recovery

First restart completed epoch 1 batches but failed writing weights at missing Polars import. No resumable checkpoint. Package lookup for Polars failed. Local launcher now uses Python CSV parsing to supply the numeric training history to Ultralytics checkpoint serialization. Training settings unchanged. Restarted 22:44:27 Dhaka. Live log cpu_restart_20261216_224427.log. First saved checkpoint remains unverified.

## 17 December 2026 · Experiment B completed

Verified all 50 CSV epochs, final checkpoint and data hashes. CPU training took 5.179 hours. Recomputed counts from saved predictions at 640 px, confidence 0.25 and matching IoU 0.50. See [paired results](A_B_cases.csv) and [analysis script](analyze_b.py).

|Panel and outcome|A|B|
|---|---:|---:|
|Fresh Liu clean photos flagged|3/23|0/23|
|Pathirana stained photos flagged|26/33|22/33|
|Pathirana clean photos flagged|1/6|1/6|
|Pathirana reference boxes localized|39/76|32/76|
|Pathirana unmatched predictions|10|7|

All three Liu alarms cleared in B (B064, B068, B071). Four new Pathirana photo misses (W008, W057, W160, W175) and no recovered positive photos. Seven original localization matches lost and none gained. The repeated Pathirana references show the same direction (25/32 to 21/32 photos, 38/72 to 32/72 boxes). B used CPU and eight more batches per epoch. Single seed, clean-only Liu and development-only Pathirana constrain attribution and generalization. A remains the stronger reference for stain sensitivity and localization at the frozen operating point. Preserve B as a negative-data trade-off result. No final journal run or protected benchmark scoring.
