"""Build the blinded development review from Step 5 candidate groups."""
import hashlib
import io
import json
import random
import runpy
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps


OUT = Path(__file__).resolve().parent
RESEARCH = OUT.parent
DATA = RESEARCH.parent / "Dataset Images/Dataset_for_Model"
AUDIT = runpy.run_path(str(RESEARCH / "step5/verify_sources.py"))
read_rows = AUDIT["read_rows"]


def main():
    destination = OUT / "reviewer_package"
    custody = OUT / "custody_only"
    if destination.exists() or custody.exists():
        raise FileExistsError("Step 6 already exists. Preserve the existing package and exports.")
    groups = read_rows(RESEARCH / "step2/provisional_groups.csv")
    pairs = read_rows(RESEARCH / "step5/pair_screen.csv")
    scene = AUDIT["scene_groups"](groups, pairs)
    excluded = {scene[r["group_id"]] for r in read_rows(RESEARCH / "step3/custody_only/sample_key.csv")}
    excluded.update(scene[p[k]] for p in pairs if p["review_decision"] == "uncertain"
                    for k in ("group_a", "group_b"))
    rng = random.Random(20261210)
    references = defaultdict(list)
    archive = next((RESEARCH / "step1/raw/islam").glob("*.coco.zip"))
    with zipfile.ZipFile(archive) as source:
        for split in ("train", "valid", "test"):
            data = json.loads(source.read(f"{split}/_annotations.coco.json"))
            names = {i["id"]: i["file_name"] for i in data["images"]}
            classes = {c["id"]: c["name"] for c in data["categories"]}
            for box in data["annotations"]:
                name = names[box["image_id"]].casefold()
                references[name].append({"label": classes[box["category_id"]], "bbox": box["bbox"]})
    masks = {r["path"]: r for r in read_rows(RESEARCH / "step5/aitex_native_codes.csv")}
    pools = defaultdict(list)
    for row in groups:
        group = scene[row["group_id"]]
        if group in excluded:
            continue
        item = dict(row, group_id=group, source_path=str(DATA / row["path"]))
        if row["folder"] == "fabric_defect":
            boxes = references[Path(row["path"]).name.casefold()]
            if boxes and boxes[0]["label"] in {"Broken_button", "Hole"}:
                pools[boxes[0]["label"]].append(dict(item, reference=boxes))
        elif row["folder"] in {"stain", "defect_free"}:
            pools[row["folder"]].append(dict(item, reference=row["folder"]))
        elif row["folder"] == "Defect_images" and int(masks[row["path"]]["positive_pixels"]) > 0:
            fabric = Path(row["path"]).stem.split("_")[-1]
            pools["positive_" + fabric].append(dict(item, reference=masks[row["path"]]))
    selected_groups = set()
    selected = []

    def sample(pool, count, batch):
        unique = {}
        for row in sorted(pool, key=lambda r: r["source_path"]):
            if row["group_id"] not in selected_groups:
                unique.setdefault(row["group_id"], row)
        for row in rng.sample(list(unique.values()), count):
            selected_groups.add(row["group_id"])
            selected.append(dict(row, batch=batch))

    for label, count in (("Broken_button", 8), ("Hole", 8), ("stain", 12), ("defect_free", 12)):
        sample(pools[label], count, "fresh_review")
    staging = Path("F:/fabricdetection/journal_source_repair_v2/extracted_staging/clean")
    known_hashes = {row["sha256"] for row in groups}
    known_pixels = {row["pixel_sha256"] for row in groups}
    for code in ("00", "01", "02", "03", "04", "05", "06"):
        count = min(2, len({row["group_id"] for row in pools["positive_" + code]}))
        if count == 0:
            continue
        sample(pools["positive_" + code], count, "strip_review")
        clean = []
        for path in sorted(staging.rglob(f"*_000_{code}.png")):
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            with Image.open(io.BytesIO(data)) as original:
                rgb = ImageOps.exif_transpose(original).convert("RGB")
                pixel_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            if digest not in known_hashes and pixel_hash not in known_pixels:
                clean.append(dict(group_id="staged_strip_" + pixel_hash, source_path=str(path),
                                  sha256=digest, reference="AITEX source-clean"))
        sample(clean, count, "strip_review")

    rng.shuffle(selected)
    with TemporaryDirectory(dir=OUT) as temporary:
        root = Path(temporary)
        package = root / "reviewer_package"
        (package / "images").mkdir(parents=True)
        key = []
        rows = ["image_id,batch,reviewed,verdict,notes"]
        for i, row in enumerate(selected, 1001):
            image_id = f"image_{i}"
            data = Path(row["source_path"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == row["sha256"]
            with Image.open(io.BytesIO(data)) as original:
                rgb = ImageOps.exif_transpose(original).convert("RGB")
                image = Image.frombytes("RGB", rgb.size, rgb.tobytes())
                image.save(package / "images" / f"{image_id}.png")
            rows.append(f"{image_id},{row['batch']},,,")
            key.append(dict(row, image_id=image_id, width=image.width, height=image.height))
        (package / "reviewer_A_images.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        template = RESEARCH / "step3/reviewer_package/annotate.html"
        page = template.read_text(encoding="utf-8")
        for old, new in (
            ("Fabric image review", "Step 6 blinded fabric review"),
            ("Calibration — first 60", "Islam and Pathirana review"),
            ("Additional texture review", "Native-resolution strip review"),
            ('value="calibration"', 'value="fresh_review"'),
            ('value="texture_review"', 'value="strip_review"'),
            ("fabric-review-A-v1", "fabric-step6-review-A-v1"),
            ("fabric-review-v1", "fabric-step6-review-v1"),
            ("download('reviewer_A_", "download('step6_reviewer_A_"),
            ("'intact_button','uncertain_button','ambiguous_region'", "'intact_button','clean_lookalike','uncertain_button','ambiguous_region'"),
            ("'other_visible_defect','ambiguous_region'", "'other_visible_defect','clean_lookalike','ambiguous_region'"),
            ("r.objects.some(b=>b.label!=='intact_button')", "r.objects.some(b=>!['intact_button','clean_lookalike'].includes(b.label))"),
            ("r.reviewed='yes';", "if(r.objects.some(b=>b.label==='clean_lookalike'&&!b.notes.trim())){status('Describe what each clean lookalike resembles in its region note.');return;}r.reviewed='yes';"),
            ("picture=image;r.width", "picture=image;$('zoom').value=image.width>=3000?'1':'fit';$('viewport').scrollLeft=0;$('viewport').scrollTop=0;r.width"),
        ):
            assert old in page, old
            page = page.replace(old, new)
        page = page.replace('const r=current();r.verdict', "const r=current();if(r.verdict!==$('verdict').value||r.notes!==$('notes').value||r.ambiguous!==($('ambiguous').checked?'yes':'no'))r.reviewed='';r.verdict")
        page = page.replace("current().objects.splice(i,1);", "current().objects.splice(i,1);current().reviewed='';")
        page = page.replace("current().objects.push(region);", "current().objects.push(region);current().reviewed='';")
        page = page.replace("draw boxes around visible defects and intact buttons", "draw boxes around visible defects, intact buttons, and clean lookalikes")
        (package / "annotate.html").write_text(page, encoding="utf-8")
        codebook = (template.parent / "CODEBOOK.md").read_text(encoding="utf-8")
        (package / "CODEBOOK.md").write_text(
            "# Step 6 review\n\n"
            "Complete Islam and Pathirana first. In the strip batch, use 100% zoom and scroll across the whole strip. "
            "Save a verdict after each image. Export the JSON at the end of each session.\n\n"
            "Use **clean lookalike** for a feature you can identify as normal that resembles a defect. "
            "Box the feature and describe what it resembles in the region note. Examples include a printed spot resembling a stain "
            "and a designed opening resembling a hole. Use **intact button** for sound button bodies. "
            "If you cannot distinguish a defect from normal variation, mark uncertainty. "
            "A normal feature can occur in an image with a defect elsewhere. Judge the whole visible image independently.\n\n"
            + codebook, encoding="utf-8"
        )
        private = root / "custody_only"
        private.mkdir()
        (private / "sample_key.json").write_text(json.dumps({"seed": 20261210, "records": key}, indent=2), encoding="utf-8")
        # Create new files under Step 6 so Windows inherits review-folder
        # permissions instead of retaining the private temporary directory ACL.
        shutil.copytree(package, destination, copy_function=shutil.copyfile)
        private.rename(custody)
    print(f"Prepared {len(selected)} development images across two batches.")


if __name__ == "__main__":
    main()
