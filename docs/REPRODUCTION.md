# Reproduction and evidence map

## Completed study

- Provenance inventory and exposure counts are checked by analysis/replay_history.py from the reduced ledgers.
- Experiment A and B development results are checked by the same entry point. The original audit, data-package and CPU-run code is retained under historical/research/step8.
- The resolution and tiling experiments are documented in docs/Development-inference-method.md and included as code under historical/research/step8/results_821n. The tested-tiling counts are in evidence/tiling_metrics.json.
- Study 2 is a design and feasibility assessment. Review docs/Crossover-feasibility.md and docs/Crossover-design-not-run.md for the blocked crossover and the cohort requirements.
- Study 3 scoring uses analysis/replay.py, which replays nine saved predictions against 80 scoring rows per fit. The retained manifests, evaluator, adapter code, verification records and current notebooks describe that workflow. The exact two Colab export ZIPs and input bundle allow the historical combined_results/analyze.py script to additionally recheck weight bytes and training metadata. The clean-only and stain-only panels maintain their original roles.
- The public-source intake and archive-audit scripts are under historical/research/journal_18/heldout_readiness. External-source audits do not supply a scored independent cohort.

## Restoring omitted artifacts

The original Colab data bundle is needed for detector refitting. The original nine final weights are needed for live inference. Match the first archive's manifest SHA-256 and each checkpoint's SHA-256 against the recorded receipts before use. The evidence folders omit photos, large third-party archives, training caches and the weights themselves. Maintain the original licences and version provenance when recovering assets.

The archival scripts preserve original relative structure and may still reference short-lived Colab work directories or the earlier Windows data locations. Historical package builders are archived for traceability and may emit earlier notebook revisions. The notebooks at the root of this package carry the later RF-DETR smoke checkpoint and background-slot fixes and the Faster R-CNN retry fixes. Environment snapshots are provided in each saved run. The reviewed metrics are based on saved inference and do not constitute a fresh GPU training reproduction. Historical reports can contain links to internal images and archives outside this package.
