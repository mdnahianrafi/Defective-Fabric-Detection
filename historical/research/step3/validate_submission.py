"""Preserve and validate reviewer A's calibration export without changing labels."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("submission", type=Path)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    raw = args.submission.read_bytes()
    data = json.loads(raw)
    if data.get("schema") != "fabric-review-v1" or data.get("reviewer") != "A":
        raise ValueError("Unsupported schema or reviewer")
    with (base / "custody_only/sample_key.csv").open(newline="", encoding="utf-8") as stream:
        key = {row["image_id"]: row for row in csv.DictReader(stream)}
    records = data["records"]
    issues = []
    labels = Counter()
    verdicts = Counter()
    saved = 0
    for image_id, source in key.items():
        if source["batch"] != "calibration":
            continue
        record = records.get(image_id)
        if record is None:
            issues.append(dict(image_id=image_id, issue="missing_calibration_record"))
            continue
        verdicts[record.get("verdict", "")] += 1
        if record.get("reviewed") == "yes":
            saved += 1
        else:
            issues.append(dict(image_id=image_id, issue="review_not_marked_saved"))
        if record.get("verdict") not in {"no_visible_defect", "target_defect_visible", "other_defect_visible", "uncertain"}:
            issues.append(dict(image_id=image_id, issue="missing_or_invalid_verdict"))
        width, height = int(source["width"]), int(source["height"])
        if record.get("width") != width or record.get("height") != height:
            issues.append(dict(image_id=image_id, issue="image_dimension_mismatch"))
        for number, box in enumerate(record.get("objects", []), 1):
            labels[box.get("label", "")] += 1
            coordinates = [box.get(name) for name in ("x_min", "y_min", "x_max", "y_max")]
            valid = all(isinstance(value, (float, int)) for value in coordinates)
            if valid:
                x1, y1, x2, y2 = coordinates
                valid = 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
            if not valid:
                issues.append(dict(image_id=image_id, issue=f"invalid_box_{number}"))
            if box.get("uncertain") == "yes":
                issues.append(dict(image_id=image_id, issue=f"uncertain_region_{number}_retain_for_review"))
        assessable = [box for box in record.get("objects", [])
                      if box.get("label") not in {"intact_button", "uncertain_button", "ambiguous_region"}
                      and box.get("uncertain") != "yes"]
        if record.get("verdict") == "no_visible_defect" and assessable:
            issues.append(dict(image_id=image_id, issue="normal_verdict_with_defect_box"))
    for image_id in records.keys() - key.keys():
        issues.append(dict(image_id=image_id, issue="unknown_image_id"))
    digest = hashlib.sha256(raw).hexdigest()
    destination = base / "submissions" / digest[:12]
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "reviewer_A_labels_original.json").write_bytes(raw)
    summary = dict(exported_at=data.get("exported_at"), submission_sha256=digest,
                   calibration_records=sum(i in records for i, row in key.items() if row["batch"] == "calibration"),
                   calibration_saved=saved, verdict_counts=dict(verdicts), box_label_counts=dict(labels),
                   issues=issues, interpretation="Technical validation only; semantic accuracy not established. Original labels unchanged.")
    (destination / "validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (destination / "needs_review.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image_id", "issue"])
        writer.writeheader()
        writer.writerows(issues)
    print(json.dumps(summary, indent=2))
    print(f"Saved original and validation report to {destination}")


if __name__ == "__main__":
    main()
