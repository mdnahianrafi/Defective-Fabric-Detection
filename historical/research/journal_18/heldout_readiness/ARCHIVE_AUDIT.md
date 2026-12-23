# Archive-level audit of ISL-Knit and StitchingNet-Seg

## ISL-Knit public mirror

The paper’s dataset, label and backup Kaggle links returned HTTP 404. A public Kaggle search surfaced three third-party mirrors with the same reported archive size and matching initial file listings. Inspected mdfaisalahmedrudro/isl-dataset-knitted using bounded ZIP range reads. The index contains 6,750 files: 3,375 photos and one YOLO text label per photo. The split counts match the paper exactly. The mirror is not authenticated by a publisher checksum. No roll, garment, lot, or acquisition metadata sidecar appears in the index. The image names include bare numbers, camera counters, timestamps and screenshots.

All 3,375 label files were parsed and checked for class IDs and numeric box format. The paper maps oil spot to ID 3 and hole to ID 4.

| Category | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Empty defect label | 205 | 46 | 106 | 357 |
| At least one hole box | 501 | 83 | 286 | 870 |
| At least one oil-spot box | 540 | 93 | 257 | 890 |

Counts are photos and classes may overlap. Of the positives, 552 hole photos carry only hole labels and 579 oil-spot photos carry only oil-spot labels. Empty files indicate publisher negatives, with full cleanliness review still pending. Found one shared image ZIP size/CRC pair across train and test, Full/train/images/1123.jpg and Full/test/images/123.jpg. Downloaded the pair and confirmed byte equality (SHA-256 3cd8183627eed4d94acd3b8e2902d48eb75ac008e2a9d479f0150295fdb3a1e0). The hole inventory has 869 distinct ZIP size/CRC entries. A further nine original image files decoded successfully. Their top-level EXIF identifies camera or time fields and provides no specimen grouping. The full image archive was not downloaded or compared to historical SHA-256 records. No sewing-error class was published. Zero primary admissions.

## StitchingNet-Seg official Figshare archive

Downloaded the 479,011,280-byte archive and matched the Figshare MD5 4a72707e58069a793ebd85287c4e81e9. Opened and decoded all 10,836 photos and 10,836 masks. Compared the COCO splits with the file lists, checked box geometry and mask/label consistency, and hashed every image against the 6,061 historical references. Zero exact historical matches. The archive contains 10,702 distinct image hashes and 65 hashes assigned to more than one publisher split. All 88 fabric-by-condition blocks occur in all three splits. The blocks, sequence numbers and COCO metadata provide no verified per-photo workpiece identifiers.

| Category | Archive frames | Distinct image hashes | Publisher-test hashes absent from its other splits |
|---|---:|---:|---:|
| Normal seam | 2,436 | 2,350 | 458 |
| Skipped stitch, broken stitch, crooked seam or overlapped stitch | 4,873 | 4,852 | 967 |
| Mixed stain and damage | 1,162 | 1,149 | 228 |

Normal seam frames are candidate controls for that close-up setup. The four sewing subtypes have localization labels and need a class crosswalk before external scoring. The mixed label cannot be counted as verified staining or tears. There is no dedicated hole class. Exact file deduplication does not identify physical specimens. Zero primary admissions.

## Current collection gap

The primary held-out evaluation still needs 200 independently verified clean specimens, 100 holes, 100 visible stains and 100 sewing errors. No training, test inference, or changes to the held-out split were made.

Files: audit_stitchingnet_seg.py, stitchingnet_seg_file_audit.csv, audit_isl_knit_mirror.py, isl_knit_mirror_index.csv and isl_knit_mirror_labels.csv.

Sources: [ISL-Knit paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11639326/), [audited ISL-Knit mirror](https://www.kaggle.com/datasets/mdfaisalahmedrudro/isl-dataset-knitted), [StitchingNet-Seg paper](https://doi.org/10.1038/s41597-026-08496-2) and [official Figshare archive](https://doi.org/10.6084/m9.figshare.31222708).

