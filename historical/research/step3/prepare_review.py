"""Prepare a metadata-blinded calibration and texture-review package.

Samples are selected using provisional groups, never assumed independent garments.
The custody directory must not be given to annotation reviewers.
"""
import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    project = Path(__file__).resolve().parents[2]
    output = Path(__file__).resolve().parent
    custody = output / "custody_only"
    package = output / "reviewer_package"
    image_dir = package / "images"
    for existing in package.glob("reviewer_*.csv"):
        with existing.open(newline="", encoding="utf-8") as stream:
            submissions = list(csv.DictReader(stream))
        has_work = bool(submissions) if existing.stem.endswith("_objects") else any(
            any(row.get(field, "").strip() for field in ("reviewed", "verdict", "elapsed_seconds", "ambiguous", "notes"))
            for row in submissions
        )
        if has_work:
            raise ValueError(f"Preserve submitted reviewer work before rebuilding: {existing}")
    for directory in (custody, image_dir):
        directory.mkdir(parents=True, exist_ok=True)
    input_path = project / "research/step2/provisional_groups.csv"
    with input_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    by_folder = defaultdict(list)
    for members in groups.values():
        representative = min(members, key=lambda item: item["path"])
        by_folder[representative["folder"]].append(representative)
    rng = random.Random(20261209)
    pilot_targets = dict(fabric_defect=30, Defect_images=10, stain=5,
                         defect_free=5, lattice=5, printed=5)
    selected = []
    for folder in sorted(pilot_targets):
        pool = sorted(by_folder[folder], key=lambda item: item["path"])
        count = 100 if folder in {"lattice", "printed"} else pilot_targets[folder]
        sample = rng.sample(pool, count)
        for position, row in enumerate(sample):
            selected.append(dict(row, batch="calibration" if position < pilot_targets[folder] else "texture_review"))
    rng.shuffle(selected)
    manifest = []
    for position, row in enumerate(selected, 1):
        image_id = f"image_{position:04d}"
        destination = image_dir / f"{image_id}.png"
        data = (project / "Dataset Images/Dataset_for_Model" / row["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Source changed: {row['path']}")
        with Image.open(io.BytesIO(data)) as original:
            pixels = ImageOps.exif_transpose(original).convert("RGB")
            clean = Image.frombytes("RGB", pixels.size, pixels.tobytes())
            clean.save(destination)
            width, height = clean.size
        manifest.append(dict(image_id=image_id, batch=row["batch"], path=row["path"],
                             folder=row["folder"], group_id=row["group_id"],
                             source_sha256=row["sha256"], review_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                             width=width, height=height))
    write_csv(custody / "sample_key.csv", manifest, list(manifest[0]))
    for reviewer in ("reviewer_A", "reviewer_B"):
        order = list(manifest)
        random.Random(f"20261209_{reviewer}").shuffle(order)
        image_rows = [dict(image_id=row["image_id"], batch=row["batch"], reviewed="", verdict="",
                           elapsed_seconds="", ambiguous="", notes="") for row in order]
        write_csv(package / f"{reviewer}_images.csv", image_rows, list(image_rows[0]))
        write_csv(package / f"{reviewer}_objects.csv", [],
                  ["image_id", "object_id", "label", "x_min", "y_min", "x_max", "y_max", "uncertain", "notes"])
    summary = dict(seed=20261209, images=len(manifest),
                   calibration_images=sum(row["batch"] == "calibration" for row in manifest),
                   additional_texture_review_images=sum(row["batch"] == "texture_review" for row in manifest),
                   selected_by_folder={folder:sum(row["folder"] == folder for row in manifest) for folder in sorted(pilot_targets)},
                   group_manifest_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
                   reviewers_available="one_human_reviewer_confirmed", annotations_completed=0,
                   test_split_assigned=False, limitations=[
                       "Grouping is provisional and can change after scene review.",
                       "The random pilot is source-balanced, not verified defect-class balanced.",
                       "Review images hide filenames, source labels, metadata and model predictions; appearance and dimensions can reveal source.",
                       "Pilot images are development material; future test assignment must exclude their final connected groups."])
    (custody / "preparation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
