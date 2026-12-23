"""Freeze evaluation membership and source references without training."""
import hashlib
import io
import json
import re
import runpy
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


STEP = Path(__file__).resolve().parent
RESEARCH = STEP.parent
DATA = RESEARCH.parent / "Dataset Images/Dataset_for_Model"
STAGE = Path("F:/fabricdetection/journal_source_repair_v2")
OUT = STEP / "evaluation_lock"
AUDIT = runpy.run_path(str(RESEARCH / "step5/verify_sources.py"))
read = AUDIT["read_rows"]
FABRICS = {"00", "02"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(f"Evaluation is already frozen at {OUT}")
    groups = read(RESEARCH / "step2/provisional_groups.csv")
    pairs = read(RESEARCH / "step5/pair_screen.csv")
    scene = AUDIT["scene_groups"](groups, pairs)
    excluded = {scene[r["group_id"]] for r in read(RESEARCH / "step3/custody_only/sample_key.csv")}
    excluded.update(scene[r[f]] for r in pairs if r["review_decision"] == "uncertain"
                    for f in ("group_a", "group_b"))
    step6 = json.loads((RESEARCH / "step6/custody_only/sample_key.json").read_bytes())
    excluded.update(r["group_id"] for r in step6["records"])
    review = STEP / "reference_review"
    source = review / "submissions/424259b6aadd"
    validation = json.loads((source / "validation.json").read_bytes())
    label_file = source / "reference_reviewer_A_labels.json"
    assert digest(label_file) == validation["sha256"]
    records = json.loads(label_file.read_bytes())["records"]
    key = {r["image_id"]: r for r in json.loads((review / "custody_only/sample_key.json").read_bytes())["records"]}
    assert not ({r["group"] for r in key.values()} & excluded)
    by_path = {r["path"]: r for r in groups}
    items, quarantine = [], []
    for r in validation["cases"]:
        i, kind = r["image_id"], r["eligible_as"]
        k = key[i]
        assert r["group"] == k["group"] and digest(DATA / k["path"]) == k["sha256"]
        if kind == "reconcile":
            quarantine.append({"id": i, "group": k["group"], "path": k["path"]})
        else:
            items.append(dict(id=i, cohort="Islam" if kind=="broken_button" else "Pathirana",
                              group=k["group"], root="local_dataset", path=k["path"], sha256=k["sha256"],
                              label=kind, review=records[i]))

    mask_files = {}
    for path in (STAGE / "extracted_staging/masks").rglob("*.png"):
        match = re.fullmatch(r"(.+)_mask(?:_?\d+)?", path.stem)
        if match:
            mask_files.setdefault(match[1], []).append(path)
    for r in read(RESEARCH / "step5/aitex_native_codes.csv"):
        name = Path(r["path"])
        fabric = name.stem.split("_")[-1]
        entry = by_path[r["path"]]
        group = scene[entry["group_id"]]
        if fabric not in FABRICS or group in excluded or not int(r["positive_pixels"]):
            continue
        assert digest(DATA / name) == entry["sha256"]
        assert int(r["masks"]) == len(mask_files[name.stem])
        with Image.open(DATA / name) as image:
            union = np.zeros((image.height,image.width),dtype=bool)
        references = []
        for path in sorted(mask_files[name.stem]):
            with Image.open(path) as mask:
                assert mask.size == (union.shape[1],union.shape[0])
                union |= np.asarray(mask.convert("L")) > 127
            references.append(dict(path=path.relative_to(STAGE).as_posix(),sha256=digest(path)))
        assert int(union.sum()) == int(r["positive_pixels"])
        items.append(dict(id=name.stem, cohort="AITEX", group=group, fabric=fabric,
                          root="local_dataset", path=r["path"], sha256=entry["sha256"],
                          label="mask_positive", source_code=r["code"], masks=references))
    original_hashes = {r["sha256"] for r in groups}
    original_pixels = {r["pixel_sha256"] for r in groups}
    for r in read(STAGE / "audit/aitex_inventory.csv"):
        fabric = r["fabric_code"]
        if r["class"] != "clean" or fabric not in FABRICS or r["middle_code"] != "000":
            continue
        relative = "extracted_staging/clean/" + r["relative_path"]
        raw = (STAGE / relative).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == r["byte_sha256"]
        with Image.open(io.BytesIO(raw)) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            pixels = hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
        group = "staged_strip_" + pixels
        if group in excluded or r["byte_sha256"] in original_hashes or pixels in original_pixels:
            continue
        items.append(dict(id=Path(r["filename"]).stem, cohort="AITEX", group=group,
                          fabric=fabric, root="aitex_staging", path=relative, sha256=r["byte_sha256"],
                          label="source_clean"))
    assert len(items)==len({r["group"] for r in items})==len({r["sha256"] for r in items})
    counts=Counter(r["label"] for r in items)
    assert counts=={"broken_button":22,"visible_stain":11,"clean_fabric":24,"mask_positive":35,"source_clean":36}
    manifest=dict(version=1,source_roots=dict(local_dataset="Dataset Images/Dataset_for_Model",aitex_staging=str(STAGE)),
                  reference_export_sha256=validation["sha256"], counts=counts, aitex_held_out_fabric_codes=sorted(FABRICS),
                  locked_groups=sorted(r["group"] for r in items), quarantined_reference_cases=quarantine,
                  items=items)
    OUT.mkdir()
    target=OUT / "manifest.json"
    target.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    (OUT / "manifest.sha256").write_text(digest(target)+"  manifest.json\n",encoding="ascii")
    print(dict(counts))


if __name__=="__main__":
    main()
