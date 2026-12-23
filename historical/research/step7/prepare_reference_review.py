"""Create the blinded fresh reference queue without assigning a test split."""
import hashlib
import io
import json
import random
import runpy
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps


OUT = Path(__file__).resolve().parent / "reference_review"
RESEARCH = OUT.parent.parent
AUDIT = runpy.run_path(str(RESEARCH / "step5/verify_sources.py"))
read_rows = AUDIT["read_rows"]


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserve the existing review at {OUT}")
    groups = read_rows(RESEARCH / "step2/provisional_groups.csv")
    pairs = read_rows(RESEARCH / "step5/pair_screen.csv")
    scene = AUDIT["scene_groups"](groups, pairs)
    excluded = {scene[r["group_id"]] for r in read_rows(RESEARCH / "step3/custody_only/sample_key.csv")}
    excluded.update(scene[p[k]] for p in pairs if p["review_decision"] == "uncertain"
                    for k in ("group_a", "group_b"))
    step6 = json.loads((RESEARCH / "step6/custody_only/sample_key.json").read_bytes())
    excluded.update(r["group_id"] for r in step6["records"])
    members = {r["member"]: r for r in read_rows(RESEARCH / "step5/islam_matches.csv")}
    pools = defaultdict(dict)
    archive = next((RESEARCH / "step1/raw/islam").glob("*.coco.zip"))
    with zipfile.ZipFile(archive) as source:
        for split in ("train", "valid", "test"):
            data = json.loads(source.read(f"{split}/_annotations.coco.json"))
            ids = {r["id"]: r["file_name"] for r in data["images"]}
            broken_id = next(c["id"] for c in data["categories"] if c["name"] == "Broken_button")
            boxes = defaultdict(list)
            for box in data["annotations"]:
                if box["category_id"] == broken_id:
                    boxes[box["image_id"]].append(box["bbox"])
            for i, reference in boxes.items():
                r = members[f"{split}/{ids[i]}"]
                g = r["screened_group"]
                if g not in excluded:
                    pools["broken_button"].setdefault(g, dict(r, group=g, reference=reference))
    for r in sorted(groups, key=lambda r: r["path"]):
        g = scene[r["group_id"]]
        if g not in excluded and r["folder"] in {"stain", "defect_free"}:
            pools[r["folder"]].setdefault(g, dict(r, group=g, reference=r["folder"]))
    assert {label: len(pool) for label, pool in pools.items()} == {
        "broken_button": 192, "stain": 359, "defect_free": 47
    }
    rng = random.Random(20261210_08)
    selected = []
    for label in ("broken_button", "stain", "defect_free"):
        selected.extend(dict(r, stratum=label) for r in rng.sample(list(pools[label].values()), 24))
    assert len({r["group"] for r in selected}) == 72
    rng.shuffle(selected)
    package = OUT / "reviewer_package"
    (package / "images").mkdir(parents=True)
    private = OUT / "custody_only"
    private.mkdir()
    rows = ["image_id,batch,reviewed,verdict,notes"]
    image_root = RESEARCH.parent / "Dataset Images/Dataset_for_Model"
    for i, r in enumerate(selected, 2001):
        name = f"image_{i}"
        raw = (image_root / r["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == r["sha256"]
        with Image.open(io.BytesIO(raw)) as original:
            rgb = ImageOps.exif_transpose(original).convert("RGB")
            clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())
            clean.save(package / "images" / (name + ".png"))
        rows.append(f"{name},reference_review,,,")
        r.update(image_id=name, width=clean.width, height=clean.height)
    template = RESEARCH / "step6/reviewer_package"
    page = (template / "annotate.html").read_text(encoding="utf-8")
    for old, new in (
        ("Step 6 blinded fabric review", "Fresh fabric reference review"),
        ('<option value="fresh_review">Islam and Pathirana review</option><option value="strip_review">Native-resolution strip review</option>',
         '<option value="reference_review">Fresh reference review</option>'),
        ("fabric-step6-review", "fabric-reference-review"),
        ("step6_reviewer_A_", "reference_reviewer_A_"),
        ("if(!/^image_\\d+$/.test(id)||!Array.isArray(r.objects))", "if(!/^image_20(?:0[1-9]|[1-6][0-9]|7[0-2])$/.test(id)||!Array.isArray(r.objects))"),
    ):
        assert old in page, old
        page = page.replace(old, new)
    (package / "annotate.html").write_text(page, encoding="utf-8")
    codebook = (template / "CODEBOOK.md").read_text(encoding="utf-8")
    codebook = codebook[codebook.index("Use **clean lookalike**"):]
    (package / "CODEBOOK.md").write_text(
        "# Fresh reference review\n\nInspect the entire visible image. Box every visible defect. "
        "Use uncertain when the photo does not show enough detail to tell a mark from a defect. "
        "Describe small or faint features in the notes so visibility and severity can be considered separately.\n\n"
        + codebook, encoding="utf-8")
    (package / "reviewer_A_images.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (private / "sample_key.json").write_text(json.dumps(dict(seed=20261210_08, records=selected), indent=2), encoding="utf-8")
    print("Prepared 72 blinded images.")


if __name__ == "__main__":
    main()
