"""Check acquisition metadata and image identities before annotation or splitting."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
FIELDS = ("view_id", "filename", "proposed_label", "site", "fabric_block", "specimen_id",
          "parent_roll_or_garment", "capture_session", "capture_time", "stain_origin")
SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Wrong column count at line {reader.line_num} in {path.name}")
            rows.append({key:value.strip() for key,value in row.items()})
        return fields, rows


def signatures(path):
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as original:
        exif = original.getexif()
        embedded = {
            "camera":bool(exif.get(271) or exif.get(272)),
            "capture_time":bool(exif.get_ifd(34665).get(36867) or exif.get(306)),
        }
        rgb = ImageOps.exif_transpose(original).convert("RGB")
    pixel_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    gray = np.asarray(rgb.convert("L").resize((32,32),Image.Resampling.LANCZOS),float)
    hashes = []
    for mirror in (gray, gray[:, ::-1]):
        for turn in range(4):
            top = dctn(np.rot90(mirror,turn),norm="ortho")[:8, :8].flatten()
            bits = top > np.median(top[1:])
            bits[0] = False
            hashes.append(int.from_bytes(np.packbits(bits).tobytes(),"big"))
    return hashlib.sha256(raw).hexdigest(), pixel_hash, rgb.size, hashes, embedded


def check(intake, folder, report):
    headers, metadata = csv_rows(intake)
    if tuple(headers) != FIELDS:
        raise ValueError("Use the columns from capture_log.csv")
    if not folder.is_dir():
        raise ValueError("Photo folder does not exist")
    features = [json.loads(line) for line in (RESEARCH/"step2/image_features.jsonl").read_text(
        encoding="utf8").splitlines()]
    old_bytes = {r["sha256"] for r in features}
    old_bytes.update(r["sha256"] for r in csv_rows(RESEARCH/"step8/independence_audit/exposure.csv")[1])
    old_pixels = {r["pixel_sha256"] for r in features}
    historical = [(r["path"],int(r["phash"],16)) for r in features]
    file_counts = Counter(r["filename"].casefold() for r in metadata)
    id_counts = Counter(r["view_id"].casefold() for r in metadata)
    results, decoded = [], []
    specimen_parents, unit_labels = defaultdict(set), defaultdict(set)
    for row in metadata:
        label = row["proposed_label"].casefold()
        path = folder / row["filename"]
        issues = [f"missing {key}" for key in FIELDS[:9] if not row[key]]
        if label not in {"clean","stain","uncertain"}:
            issues.append("unknown proposed label")
        if label == "stain" and row["stain_origin"] not in ("natural","staged","unknown"):
            issues.append("record stain origin as natural, staged or unknown")
        valid_path = path.resolve().parent == folder.resolve() and path.suffix.lower() in SUFFIXES
        if not valid_path:
            issues.append("use a supported name directly in the photo folder")
        elif not path.is_file():
            issues.append("photo missing")
        if file_counts[row["filename"].casefold()] > 1 or id_counts[row["view_id"].casefold()] > 1:
            issues.append("repeated view ID or filename")
        specimen = row["specimen_id"].casefold()
        unit = row["parent_roll_or_garment"].casefold()
        record = dict(filename=row["filename"],view_id=row["view_id"],specimen_id=specimen,
                      parent=unit,label=label,prior_near=[],batch_near=[],issues=issues)
        results.append(record)
        # Missing provenance keeps a photo on hold but still allows read-only image screening.
        if not valid_path or not path.is_file():
            continue
        try:
            raw, pixels, size, rotations, embedded = signatures(path)
        except (OSError, ValueError, Image.DecompressionBombError):
            issues.append("decoding failed")
            continue
        record.update(sha256=raw,pixel_sha256=pixels,size=size,embedded=embedded)
        if specimen and unit:
            specimen_parents[specimen].add(unit)
        if raw in old_bytes or pixels in old_pixels:
            issues.append("exact file or oriented pixel match to a historical photo")
        for earlier, signature in historical:
            distance = min((signature ^ x).bit_count() for x in rotations)
            if distance <= 12:
                record["prior_near"].append(dict(path=earlier,distance=distance))
        for other, variants in decoded:
            if raw == other["sha256"] or pixels == other["pixel_sha256"]:
                issues.append("exact repeat within the batch")
                other["issues"].append("exact repeat within the batch")
            if not unit or unit != other["parent"]:
                distance = min((x ^ y).bit_count() for x in rotations for y in variants)
                if distance <= 12:
                    record["batch_near"].append(dict(view_id=other["view_id"],distance=distance))
                    other["batch_near"].append(dict(view_id=row["view_id"],distance=distance))
        decoded.append((record,rotations))

    for record,_ in decoded:
        if len(specimen_parents[record["specimen_id"]])>1:
            record["issues"].append("same specimen uses conflicting parent IDs")
        if not record["issues"]:
            unit_labels[record["parent"]].add(record["label"])
    for record in results:
        record["state"] = ("hold" if record["issues"] else
                           "review similarity" if record["prior_near"] or record["batch_near"]
                           else "review label and provenance")
    logged = {r["filename"].casefold() for r in metadata}
    unlisted = sorted(p.name for p in folder.iterdir() if p.is_file()
                      and p.suffix.lower() in SUFFIXES and p.name.casefold() not in logged)
    summary = dict(
        registered_views=len(metadata), decoded_views=len(decoded), unlisted_photos=unlisted,
        issue_views=sum(bool(r["issues"]) for r in results), groups_for_review=len(unit_labels),
        groups_by_proposed_labels=Counter("+".join(sorted(labels)) for labels in unit_labels.values()),
        approved_groups=0, split_assigned=False)
    report.write_text(json.dumps(dict(summary=summary,views=results),indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intake", type=Path, default=HERE/"capture_log.csv")
    parser.add_argument("--photos", type=Path, default=HERE/"photos")
    parser.add_argument("--report", type=Path, default=HERE/"intake_report.json")
    args = parser.parse_args()
    if args.intake.resolve() == args.report.resolve():
        parser.error("The report must be a separate file from the capture log")
    check(args.intake,args.photos,args.report)
