"""Reproduce descriptive Step 4 counts from the latest reviewed development sample."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    project = Path(__file__).resolve().parents[2]
    output = Path(__file__).resolve().parent
    step3 = project / "research/step3"
    submission = step3 / "submissions/4c8b3a4a09fc/reviewer_A_labels_original.json"
    raw = submission.read_bytes()
    records = json.loads(raw)["records"]
    with (step3 / "custody_only/sample_key.csv").open(newline="", encoding="utf-8") as stream:
        key = {row["image_id"]: row for row in csv.DictReader(stream)}
    assert set(records) == set(key) and len(records) == 250
    assert all(record["reviewed"] == "yes" for record in records.values())
    source_rows = []
    for folder in sorted({row["folder"] for row in key.values()}):
        ids = [image_id for image_id, row in key.items() if row["folder"] == folder]
        verdicts = Counter(records[image_id]["verdict"] for image_id in ids)
        source_rows.append(dict(folder=folder, reviewed_images=len(ids),
                                no_visible_defect=verdicts["no_visible_defect"],
                                target_defect_visible=verdicts["target_defect_visible"],
                                uncertain=verdicts["uncertain"]))
    labels = sorted({box["label"] for record in records.values() for box in record["objects"]})
    class_rows = []
    for label in labels:
        ids = [image_id for image_id, record in records.items()
               if any(box["label"] == label for box in record["objects"])]
        boxes = [box for record in records.values() for box in record["objects"] if box["label"] == label]
        class_rows.append(dict(label=label, boxes=len(boxes), images=len(ids),
                               provisional_groups=len({key[image_id]["group_id"] for image_id in ids}),
                               uncertain_boxes=sum(box["uncertain"] == "yes" for box in boxes),
                               folders=";".join(sorted({key[image_id]["folder"] for image_id in ids})),
                               locked_test_groups=0))
    write_csv(output / "reviewed_source_verdicts.csv", source_rows)
    write_csv(output / "reviewed_class_support.csv", class_rows)

    # Source-aware discrepancy audit after independent human first-pass review.
    # These references do not overwrite the human labels or establish perfect truth.
    staging = Path("F:/fabricdetection/journal_source_repair_v2/extracted_staging")
    masks = list((staging / "masks").rglob("*.png"))
    source_images = {path.name: path for path in (staging / "defect").rglob("*.png")}
    mask_rows = []
    for image_id, row in key.items():
        if row["folder"] != "Defect_images":
            continue
        image_name = Path(row["path"]).name
        candidates = [path for path in masks if path.stem == Path(image_name).stem + "_mask"
                      or path.stem.startswith(Path(image_name).stem + "_mask_")]
        union = np.zeros((int(row["height"]), int(row["width"])), dtype=bool)
        for path in candidates:
            with Image.open(path) as mask:
                pixels = np.asarray(mask.convert("L")) > 127
            if pixels.shape != union.shape:
                raise ValueError(f"Mask dimensions disagree: {path}")
            union |= pixels
        source_image = source_images.get(image_name)
        source_matches = bool(source_image and hashlib.sha256(source_image.read_bytes()).hexdigest() == row["source_sha256"])
        ys, xs = np.where(union)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else []
        mask_rows.append(dict(image_id=image_id, filename=image_name,
                              reviewer_verdict=records[image_id]["verdict"],
                              matching_original_sha256=source_matches, masks_found=len(candidates),
                              positive_mask_pixels=int(union.sum()), mask_bbox=json.dumps(bbox),
                              mask_sha256=";".join(hashlib.sha256(path.read_bytes()).hexdigest() for path in candidates)))
    write_csv(output / "aitex_mask_discrepancies.csv", mask_rows)
    with (project / "research/step2/near_duplicate_review.csv").open(newline="", encoding="utf-8") as stream:
        pairs = list(csv.DictReader(stream))
    reviewed_groups = {row["group_id"] for row in key.values()}
    touching = [pair for pair in pairs if pair["group_a"] in reviewed_groups or pair["group_b"] in reviewed_groups]
    write_csv(output / "reviewed_sample_group_links_pending.csv", touching)
    summary = dict(submission_sha256=hashlib.sha256(raw).hexdigest(),
                   reviewed_images=250, verdicts=dict(Counter(record["verdict"] for record in records.values())),
                   source_rows=source_rows, class_rows=class_rows,
                   aitex_mask_images=len(mask_rows),
                   aitex_matching_originals=sum(row["matching_original_sha256"] for row in mask_rows),
                   aitex_nonempty_mask_images=sum(row["positive_mask_pixels"] > 0 for row in mask_rows),
                   aitex_clean_verdicts_with_nonempty_mask=sum(row["reviewer_verdict"] == "no_visible_defect" and row["positive_mask_pixels"] > 0 for row in mask_rows),
                   unresolved_sample_neighbor_links=len(touching),
                   independent_test_groups_verified=0,
                   conclusion="Proceed with annotation recovery, semantic reconciliation, and methodology design; full training and confirmatory effectiveness testing are not yet justified.")
    (output / "feasibility_evidence.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
