"""Count remaining evaluation candidates and summarize development evidence."""
import hashlib
import json
import re
import runpy
import zipfile
import io
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageOps


OUT = Path(__file__).resolve().parent
RESEARCH = OUT.parent
STAGING = Path("F:/fabricdetection/journal_source_repair_v2")
AUDIT = runpy.run_path(str(RESEARCH / "step5/verify_sources.py"))
read_rows = AUDIT["read_rows"]


def main():
    groups = read_rows(RESEARCH / "step2/provisional_groups.csv")
    pairs = read_rows(RESEARCH / "step5/pair_screen.csv")
    scene = AUDIT["scene_groups"](groups, pairs)
    by_path = {r["path"]: scene[r["group_id"]] for r in groups}
    excluded = {scene[r["group_id"]] for r in read_rows(RESEARCH / "step3/custody_only/sample_key.csv")}
    excluded.update(scene[p[k]] for p in pairs if p["review_decision"] == "uncertain"
                    for k in ("group_a", "group_b"))
    step6 = RESEARCH / "step6"
    key = json.loads((step6 / "custody_only/sample_key.json").read_bytes())["records"]
    excluded.update(r["group_id"] for r in key)
    submission = step6 / "submissions/718cd5ae5f2b"
    raw = (submission / "step6_reviewer_A_labels (3).json").read_bytes()
    validation = json.loads((submission / "validation.json").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == validation["sha256"]
    reviews = json.loads(raw)["records"]
    assert set(reviews) == {r["image_id"] for r in key}
    assert all(r["reviewed"] == "yes" for r in reviews.values())

    candidates = defaultdict(set)
    for row in groups:
        if row["folder"] in {"stain", "defect_free", "printed", "lattice"}:
            candidates[row["folder"]].add(by_path[row["path"]])
    matches = {r["member"]: r for r in read_rows(RESEARCH / "step5/islam_matches.csv")}
    with zipfile.ZipFile(next((RESEARCH / "step1/raw/islam").glob("*.coco.zip"))) as archive:
        for split in ("train", "valid", "test"):
            data = json.loads(archive.read(f"{split}/_annotations.coco.json"))
            ids = {r["id"]: matches[f"{split}/{r['file_name']}"]["screened_group"] for r in data["images"]}
            names = {r["id"]: r["name"] for r in data["categories"]}
            boxed = set()
            for box in data["annotations"]:
                boxed.add(box["image_id"])
                candidates[names[box["category_id"]]].add(ids[box["image_id"]])
            candidates["Islam no source box"].update(ids[i] for i in ids.keys() - boxed)

    aitex = defaultdict(set)
    for row in read_rows(RESEARCH / "step5/aitex_native_codes.csv"):
        path = row["path"]
        fabric = Path(path).stem.split("_")[-1]
        if fabric in {"00", "01", "02", "03", "04", "05", "06"} and int(row["positive_pixels"]):
            group = by_path[path]
            aitex[fabric, "mask_positive"].add(group)
            candidates[f"AITEX code {row['code']} with nonempty mask"].add(group)

    known_hashes = {r["sha256"] for r in groups}
    known_pixels = {r["pixel_sha256"] for r in groups}
    clean_index = read_rows(STAGING / "audit/aitex_inventory.csv")
    clean_files = set()
    for r in clean_index:
        if r["class"] != "clean" or not re.fullmatch(r"\d{4}_000_0[0-6]\.png", r["filename"]):
            continue
        path = STAGING / "extracted_staging/clean" / r["relative_path"]
        raw_image = path.read_bytes()
        digest = hashlib.sha256(raw_image).hexdigest()
        assert digest == r["byte_sha256"]
        with Image.open(io.BytesIO(raw_image)) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            pixel_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        if digest in known_hashes or pixel_hash in known_pixels:
            continue
        group = "staged_strip_" + pixel_hash
        aitex[r["fabric_code"], "source_clean"].add(group)
        clean_files.add(digest)
    assert all(r["sha256"] in clean_files and any(
        r["group_id"] in members for (fabric, kind), members in aitex.items() if kind == "source_clean"
    ) for r in key if r["reference"] == "AITEX source-clean")

    observed = defaultdict(Counter)
    for row in key:
        record = reviews[row["image_id"]]
        reference = row["reference"]
        if row["batch"] == "strip_review":
            label = "AITEX mask" if isinstance(reference, dict) else "AITEX clean"
        elif isinstance(reference, list):
            label = reference[0]["label"]
        else:
            label = reference
        observed[label][record["verdict"]] += 1
        for box_label in {b["label"] for b in record["objects"] if b["uncertain"] != "yes"}:
            observed[label]["images_with_" + box_label] += 1

    report = dict(
        candidates_outside_both_development_batches_and_uncertain_links={
            label: len(members - excluded) for label, members in sorted(candidates.items())
        },
        aitex_by_fabric={f"{fabric} {kind}": len(members - excluded)
                         for (fabric, kind), members in sorted(aitex.items())},
        step6_by_source_reference=observed,
        strip_reference_comparison=validation["strip_comparison"],
        step6_clean_lookalike_boxes=validation["lookalike_boxes"],
        locked_test_groups=0,
    )
    (OUT / "eligibility_evidence.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
