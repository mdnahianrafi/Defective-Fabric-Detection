# Fabric Defect Detection Using Deep Learning

This repository package accompanies *Fabric Defect Detection Using Deep Learning: YOLO26n, Faster R-CNN, and RF-DETR Nano*, by Md Nahian Rafi, Md Rafiul Awal, Borhanuddin Fahad and Pobon Shaha. This repository contains the training notebooks, analysis scripts, experimental evidence and inspection prototype.

## Model training notebooks

| Model | Google Colab notebook |
|---|---|
| YOLO26n | [YOLO26n.ipynb](notebooks/YOLO26n.ipynb) |
| Faster R-CNN | [FasterRCNN.ipynb](notebooks/FasterRCNN.ipynb) |
| RF-DETR Nano | [RF_DETR_Nano.ipynb](notebooks/RF_DETR_Nano.ipynb) |

These notebooks contain the baseline and diverse training workflows. Training is disabled by default. The original data archive and GPU runtime are required to reproduce training.

## Reproduce the paper outputs

From the repository root, install the analysis-only dependencies, then run the CPU-only checks.

```bash
python -m pip install -r requirements-analysis.txt
python analysis/replay_history.py
python analysis/replay.py
python analysis/sensitivity.py
python analysis/make_figures.py --output figures
python analysis/make_confusion.py figures
```

The first replay checks the provenance totals and core A/B pilot counts. The second recomputes the complete Study 3 results for all ten fits from saved predictions. The figure script generates matching PDF and 450 dpi TIFF files. Raw photos, original checkpoint binaries and GPU dependencies are unnecessary for these commands.

## Repository contents

| Path | Contents |
|---|---|
| analysis/ | Scoring, archived-output verification, figure generation and current Study 3 model adapters |
| [analysis/make_figures.py](analysis/make_figures.py#L55-L96) | Matplotlib source for Figure 2, the detector architecture and shared prediction workflow. Run the figure command above to generate Fig2.pdf, Fig2.png and Fig2.tif. |
| [demo/](demo/README.md) | Local HTML inspection page using RF-DETR Nano with an adjustable cutoff starting at 25%. |
| notebooks/ | Current Colab workflow for the three completed Study 3 detector implementations. Training switches default to off. |
| evidence/study3/ | Ten saved prediction and metric pairs, references, training metadata, run receipts, exact intervals, photo outcomes and final checkpoint digests |
| evidence/pilots/ | A/B numerical predictions, references and run records |
| evidence/audit/ | Reduced exposure ledgers used to check the provenance totals. Original source filenames were omitted. |
| manifests/ | Original Study 3 alias-keyed training and evaluation manifest |
| docs/ | Design, evidence, limitations and release notes |
| historical/research/ | Original-generation scripts and Colab notebooks from the audit, pilot development, recovery, experimental planning, data preparation, Study 3 and external audits |

## Model training and checkpoint access

The current notebooks expect the original verified Study 3 bundle, byte-for-byte. Its name on Drive is inputs-study3-597.zip, under MyDrive/Fabric_Journal_18/study3_597. Its SHA-256 is b6b258a27463536ab7178b2c066cfe80a46c9b6ddfe9b71ccd063069926990cb. The exported manifest describes the archived inputs. It is not an image archive. Use the original licensed copy if reproducing fits. For inference, use the final checkpoints matching evidence/study3/verification.csv. In Faster R-CNN the exported previous.pt is an earlier epoch, while the checked final weights are last.pt. RF-DETR uses last.ckpt.

See docs/REPRODUCTION.md for artifact and historical dependency details. The older scripts are an archive of the research workflow. Some expect local drives, original data archives, intermediate manifests, reviewer exports or libraries from their respective runs. Use the current analysis entry points for the paper's numerical results.

## Before a public release

Confirm rights for the source datasets, derived numerical annotations and checkpoint redistribution. This package omits raw photos, model weights, large dataset/download archives, private conversation logs, caches and saved notebook outputs. An open-source licence for the project code and a permanent repository/archive identifier remain author decisions. A final independent eight-class test, production claims and the web demonstration are outside the completed experiments.

## Manuscript figures

Figure 1 is drawn entirely in Matplotlib using text, patches and arrows (vector PDF). To regenerate only this figure, run `python analysis/methodology.py --output figures`. This also writes the 450 dpi PNG and TIFF versions. No data downloads or model fitting are needed.

| Paper | Output file | Source in analysis/ |
|---|---|---|
| 1. Study workflow | Fig1.pdf | [methodology.py](analysis/methodology.py) via make_figures.py |
| 2. Detector architecture | Fig2.pdf | make_figures.py |
| 3. Accuracy and localization | Fig3.pdf | make_figures.py |
| 4. Confusion matrices | Confusion.pdf | make_confusion.py |
| 5. Threshold sensitivity | Fig4.pdf | make_figures.py |
| 6. Annotated examples | Fig5.pdf | make_detection_panel.py, make_training_examples.py, combine_fig5.py |
| 7. External results | external_sources.pdf | plot_external.py |
| 8. Web workflow | Fig6.pdf | make_web_workflow.py |
| 9. Browser examples | Fig7.pdf | make_web_panels.py |

## Photograph reuse and additional inputs

Figure 6A contains three Pathirana photographs. Confirm redistribution rights and attribution before public release. The GitHub archive excludes the photographs. To reproduce the comparison from the GitHub project root, run python analysis/make_detection_panel.py path/to/inputs-study3-597.zip panel_a with the original Study 3 input bundle. The plot uses archived baseline predictions at seed 20261213 and the 0.25 cutoff.

Figure 6B includes three Islam training photos showing a hole, a tear and a broken button. Check reuse rights before publishing these as well. Reproduce with Python 3.11+ using python analysis/make_training_examples.py inputs-study3-597.zip results-001.zip supporting from the GitHub project root, substituting the paths to the original input and Drive ZIP containing the baseline Faster R-CNN last.pt. This runs CPU inference only. The supplemental JSON records package versions, references, predictions and the checkpoint digest.

Combine the two parts with PyMuPDF and Pillow using python analysis/combine_fig5.py panel_a/Fig5.pdf supporting/S1_Fig.pdf figures. The original training panel filename is retained for reproducibility.
Run python analysis/make_web_workflow.py inputs-study3-597.zip figures with the private input bundle and prepared RF-DETR Nano weights for Figure 8. Place the browser captures web-upload.png and web-result.png from the Overleaf figures folder in the output figures folder before running. Use analysis/make_web_panels.py with SCREEN_DIR set to the original author screenshots for Figure 9. Requires matplotlib, Pillow and PyMuPDF. Screenshots are excluded from the code package pending reuse clearance.

The sensitivity script reproduces evidence/study3/sensitivity.csv from archived photo scores. The paired bootstrap draws the same photographs for all six runs. The alternative calibration rule is exploratory.

## Exploratory external evaluation

Run these commands from the repository root to rebuild S6 and S7 from saved outputs. They need only Python and do not load the models.

```bash
python analysis/select_external.py
python analysis/alarm_counts.py
python analysis/region_check.py
```

S6 checks the 800 original image decisions across ten runs at 0.25 and adds 492 external decisions from the three baseline checkpoints. Keep calibration, evaluation and clean textures separate. S7 summarizes the external photographs by collection. For BDFD9, a localized photograph has at least one predicted box with IoU at least 0.50 against its sole annotation. A typed match also requires the corresponding class. Oil spots map to visible stain. No verified clean controls accompany these BDFD9 cases. The other two archives are scored for any alert only. Empty labels indicate no recorded defect.

The two selection files in evidence/external contain ordered lists of source, label, archive path and SHA-256. BDFD9 uses the 44 conservative positives in evidence/bdfd9_visual_screen.csv. The admitted field concerns eligibility for an independent test. StitchingNet-Seg uses unique consistent test images with masks matching label status. ISL-Knit uses the Full/test split of the [audited mirror](https://www.kaggle.com/datasets/mdfaisalahmedrudro/isl-dataset-knitted), excluding repeated image size and CRC pairs. The latter two samples use ascending SHA-256 of UTF-8 "20261213/" followed by the test path (omit the dataset/ prefix for StitchingNet-Seg) within each category. See docs/External-archive-audit.md. Specimen independence remains unverified.

Optional CPU inference requires the demo environment and original baseline weights described in demo/README.md. In a fresh copy, first move the six existing JSONL prediction files out of evidence/external to retain them for comparison. The runner resumes existing files. Place StitchingNet-Seg.zip under ARCHIVES/public_staging and extract ISL-Knit under KNIT so that KNIT/Full/test/images exists. Substitute the actual paths in these commands.

```bash
python analysis/external_check.py ARCHIVES BDFD9_v3.zip
python analysis/external_check.py KNIT
python analysis/select_external.py
python analysis/alarm_counts.py
python analysis/region_check.py BDFD9_v3.zip
```

The last command also reconstructs the normalized BDFD9 reference boxes from publisher labels. The six original local_* and knit_* JSONL files retain detections at or above 0.25 in normalized left, top, right, bottom coordinates. They cannot reproduce a lower cutoff or a full score curve.

## Main results in JSON

Start with [results/model_comparison.json](results/model_comparison.json). Run python analysis/export_results.py to regenerate all five files from the archived CSVs without training. See [results/README.md](results/README.md) for the scope of each file.


## Paired external evaluation

Run the following from the repository root with the analysis dependencies. No checkpoints are needed for this replay.

~~~bash
python analysis/select_external.py
python analysis/compare_external.py
python analysis/plot_external.py
~~~

The comparison checks the training union and partition separation, verifies the file order and checkpoint digests against the receipts, and compares baseline detections at 0.25 with the original exports. It writes evidence/external/paired_metrics.csv (S8), results/paired_external.json and six Matplotlib figures under results/plots. Figure 7 in the paper uses external_sources.pdf. The other plots show confusion matrices, ROC curves (dots at 0.25), classification metrics, class-specific AP and sensitivity to sample composition.

To repeat CPU inference with the demo dependencies and authorized original files, use a fresh output location by moving only the six run-named *_20261213_*.jsonl files out of evidence/external in a working copy. The runner verifies and resumes existing rows. Keep the original local_* and knit_* files for the cross-check. Place each checkpoint in WEIGHTS/<run_id>/ using last.pt for YOLO26n and Faster R-CNN or last.ckpt for RF-DETR Nano. KNIT must contain Full/test/images. Run the following and then repeat the replay above.

~~~bash
python analysis/paired_external.py BDFD9_v3.zip StitchingNet-Seg.zip KNIT WEIGHTS
~~~

Each row stores a photograph digest and up to 100 scored boxes in normalized corner coordinates at a 0.001 export floor. The study decision threshold remains 0.25. The diverse comparison was added after inspecting baseline results. Training and calibration used none of these 164 files. Exact file checks cannot confirm distinct physical specimens.
