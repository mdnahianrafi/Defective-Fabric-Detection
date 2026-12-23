"""Reproduce the Step 5 source audit without creating a model split."""
import csv
import hashlib
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


OUT = Path(__file__).resolve().parent
RESEARCH = OUT.parent
IMAGES = RESEARCH.parent / "Dataset Images/Dataset_for_Model"
MASKS = Path("F:/fabricdetection/journal_source_repair_v2/extracted_staging/masks")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scene_groups(groups, pairs):
    parent = {r["group_id"]: r["group_id"] for r in groups}

    def find(g):
        while g != parent[g]:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    for pair in pairs:
        if pair["review_decision"] == "same_scene":
            a, b = sorted([find(pair["group_a"]), find(pair["group_b"])])
            parent[b] = a
    return {g: find(g) for g in parent}


def main():
    groups = read_rows(RESEARCH / "step2/provisional_groups.csv")
    by_path = {r["path"]: r for r in groups}
    pairs = read_rows(OUT / "pair_screen.csv")
    queued = read_rows(RESEARCH / "step2/near_duplicate_review.csv")
    assert [(p["candidate_id"], p["path_a"], p["path_b"]) for p in pairs] == [
        (p["candidate_id"], p["path_a"], p["path_b"]) for p in queued]
    scene = scene_groups(groups, pairs)
    uncertain = {scene[p[k]] for p in pairs if p["review_decision"] == "uncertain"
                 for k in ("group_a", "group_b")}
    key = read_rows(RESEARCH / "step3/custody_only/sample_key.csv")
    development = {scene[r["group_id"]] for r in key}
    submission = RESEARCH / "step3/submissions/4c8b3a4a09fc/reviewer_A_labels_original.json"
    records = json.loads(submission.read_bytes())["records"]
    assert set(records) == {r["image_id"] for r in key}
    support = defaultdict(set)
    boxes = Counter()
    local = {Path(r["path"]).name.casefold(): r for r in groups if r["folder"] == "fabric_defect"}
    archive = RESEARCH / "step1/raw/islam"
    meta = json.loads((archive / "source_metadata.json").read_bytes())
    zpath = archive / meta["filename"]
    assert hashlib.sha256(zpath.read_bytes()).hexdigest() == meta["content_details"]["sha256_hash"]
    annotations = defaultdict(list)
    matches, geometry, source_splits = [], [], defaultdict(set)
    with zipfile.ZipFile(zpath) as z:
        for split in ("train", "valid", "test"):
            data = json.loads(z.read(f"{split}/_annotations.coco.json"))
            cats = {r["id"]: r["name"] for r in data["categories"]}
            ids = {}
            for im in data["images"]:
                row = local[im["file_name"].casefold()]
                path = row["path"]
                member = split + "/" + im["file_name"]
                digest = hashlib.sha256(z.read(member)).hexdigest()
                assert digest == row["sha256"] == hashlib.sha256((IMAGES / path).read_bytes()).hexdigest()
                with Image.open(IMAGES / path) as picture:
                    assert picture.size == (im["width"], im["height"])
                assert im["id"] not in ids
                ids[im["id"]] = path, im["width"], im["height"]
                family = scene[row["group_id"]]
                source_splits[family].add(split)
                matches.append(dict(member=member, coco_id=im["id"], path=path, sha256=digest,
                                    original_group=row["group_id"], screened_group=family))
            assert len({a["id"] for a in data["annotations"]}) == len(data["annotations"])
            for a in data["annotations"]:
                path, width, height = ids[a["image_id"]]
                label = cats[a["category_id"]]
                x, y, w, h = a["bbox"]
                assert all(map(math.isfinite, (x,y,w,h))) and w > 0 and h > 0
                over = max(0, -x, -y, x+w-width, y+h-height)
                if over > 1e-8:
                    geometry.append(dict(path=path, split=split, annotation_id=a["id"], label=label,
                                         bbox=json.dumps(a["bbox"]), overrun_px=round(over,4)))
                annotations[path].append((label, a["bbox"]))
                support["Islam", label].add(path)
                boxes["Islam", label] += 1
    assert len(matches) == len(local) == len({r["path"] for r in matches})
    write_rows("islam_matches.csv", matches)
    write_rows("box_boundary_flags.csv", geometry)
    mask_paths = defaultdict(list)
    for f in MASKS.rglob("*.png"):
        match = re.fullmatch(r"(.+)_mask(?:_?\d+)?", f.stem)
        assert match, f
        mask_paths[match[1]].append(f)
    assert mask_paths
    mask_review = {Path(r["path"]).stem:r for r in key if r["folder"]=="Defect_images"}
    reference = {r["image_id"]:r for r in read_rows(RESEARCH/"step4/aitex_mask_discrepancies.csv")}
    case_notes = {
        "0008":"Very small dark dash against diagonal weave, comparable marks nearby.",
        "0077":"Long low-contrast disturbance across the regular weave, fine boundary difficult to trace unaided.",
        "0115":"Broad tonal change near lower edge, exact extent weak against periodic weave.",
        "0135":"Discrete dark speck within diagonal weave at marked site.",
        "0180":"Vertical run of local irregularities at source site. Source code 027 denotes knots.",
        "0197":"Small dark interruption in the close diagonal ribs.",
        "0203":"Small dark cluster interrupts otherwise regular ribs.",
        "0205":"Subtle local disruption of weave. Source outline helps distinguish its extent.",
        "0224":"Short dark horizontal mark near top of strip.",
        "0245":"Small dark elongation against a coarse grid, weak unaided contrast.",
    }
    case_rows = []
    mask_rows = []
    for row in groups:
        path, folder = row["path"], row["folder"]
        if folder == "fabric_defect":
            if not annotations[path]:
                support["Islam", "no source box"].add(path)
        elif folder == "Defect_images":
            stem = Path(path).stem
            code = stem.split("_")[1]
            files = sorted(mask_paths.get(stem, []))
            with Image.open(IMAGES / path) as picture:
                union = np.zeros((picture.height, picture.width), dtype=bool)
            for f in files:
                with Image.open(f) as mask:
                    pixels = np.asarray(mask.convert("L")) > 127
                assert pixels.shape == union.shape
                union |= pixels
            positive = int(union.sum())
            mask_rows.append(dict(path=path, code=code, masks=len(files), positive_pixels=positive))
            support["AITEX", "code "+code].add(path)
            if stem in mask_review:
                sample = mask_review[stem]
                image_id = sample["image_id"]
                prior = reference[image_id]
                assert hashlib.sha256((IMAGES/path).read_bytes()).hexdigest() == sample["source_sha256"]
                assert ";".join(hashlib.sha256(f.read_bytes()).hexdigest() for f in files) == prior["mask_sha256"]
                assert positive == int(prior["positive_mask_pixels"]) and positive > 0
                rec = records[image_id]
                covered = np.zeros_like(union)
                for obj in rec["objects"]:
                    covered[obj["y_min"]:obj["y_max"],obj["x_min"]:obj["x_max"]] = True
                case_rows.append(dict(image_id=image_id, path=path, source_code=code, original_verdict=rec["verdict"],
                                      native_mask_bbox=prior["mask_bbox"], positive_pixels=positive,
                                      mask_pixels_in_reviewer_boxes=int((union & covered).sum()),
                                      assistant_source_aware_observation=case_notes[image_id[-4:]],
                                      disposition="source-mask positive; withhold from verified clean"))
        else:
            source = "Liu" if folder in {"lattice","printed"} else "Pathirana"
            support[source, folder].add(path)
    write_rows("aitex_native_codes.csv", mask_rows)
    write_rows("aitex_case_recheck.csv", sorted(case_rows,key=lambda r:r["image_id"]))
    positive_masks = {r["path"] for r in mask_rows if r["positive_pixels"]}
    islam_review = []
    for row in key:
        rec = records[row["image_id"]]
        for obj in rec["objects"]:
            label = obj["label"]
            support["reviewer A / "+row["folder"], label].add(row["path"])
            boxes["reviewer A / "+row["folder"], label] += 1
        if row["folder"] == "fabric_defect":
            anns = annotations[row["path"]]
            islam_review.append(dict(image_id=row["image_id"], path=row["path"], verdict=rec["verdict"],
                                     source_boxes=json.dumps(anns), reviewer_boxes=json.dumps(rec["objects"])))
    write_rows("islam_calibration_comparison.csv", islam_review)
    counts = []
    for (source,label),paths in sorted(support.items()):
        before = {by_path[p]["group_id"] for p in paths}
        after = {scene[g] for g in before}
        counts.append(dict(source=source, label=label, images=len(paths), boxes=boxes.get((source,label),""),
                           original_groups=len(before), screened_groups=len(after), development=len(after & development),
                           outside_development=len(after-development),
                           outside_dev_and_uncertain_links=len(after-development-uncertain),
                           nonempty_mask_images=len(paths & positive_masks) if source=="AITEX" else ""))
    write_rows("class_group_support.csv", counts)
    split_counts = Counter("+".join(sorted(s)) for s in source_splits.values())
    print("source splits by screened group",split_counts)
    print("source test images linked to train",sum(r["member"].startswith("test/") and "train" in source_splits[r["screened_group"]] for r in matches))
    print("pairs",Counter(p["review_decision"] for p in pairs),"all screened groups",len(set(scene.values())))
    print("bounds",len(geometry),max(r["overrun_px"] for r in geometry))
    print("multi-class images",sum(len({name for name,_ in a}) > 1 for a in annotations.values()))


if __name__ == "__main__":
    main()
