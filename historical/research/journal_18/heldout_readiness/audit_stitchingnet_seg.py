from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import csv
import hashlib
import io
import json
from PIL import Image

here = Path(__file__).resolve().parent
research = here.parents[1]
archive = here / "public_staging/StitchingNet-Seg.zip"
with archive.open("rb") as stream:
    assert hashlib.file_digest(stream, "md5").hexdigest() == "4a72707e58069a793ebd85287c4e81e9"
def hashes(file, column):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return {row[column] for row in csv.DictReader(stream)}
ledger = research / "step8/independence_audit"
historical = hashes(ledger/"exposure.csv", "sha256") | hashes(ledger/"staged.csv", "hash")
assert len(historical) == 6061
data = []
groups = defaultdict(set)
image_keys = set()
with ZipFile(archive) as z:
    files = set(z.namelist())
    for split in ("train","val","test"):
        coco = json.loads(z.read(f"coco_annotations/coco_{split}.json"))
        split_list = z.read(f"splits/{split}.txt").decode().splitlines()
        by_class = {item["id"]:item["name"] for item in coco["categories"]}
        by_image = defaultdict(list)
        for ann in coco["annotations"]:
            by_image[ann["image_id"]].append(ann)
        assert set(by_image).issubset({item["id"] for item in coco["images"]})
        assert len(split_list)==len(coco["images"])
        assert set(split_list)=={PurePosixPath(item["file_name"]).stem for item in coco["images"]}
        for item in coco["images"]:
            relative = PurePosixPath(item["file_name"])
            assert len(relative.parts)==4 and relative.parts[2]=="image"
            fabric, label = relative.parts[:2]
            assert relative.stem not in image_keys
            image_keys.add(relative.stem)
            groups[fabric,label].add(split)
            photos = z.read(f"dataset/{relative}")
            mask_name = f"dataset/{relative.parent.parent}/mask/{relative.stem}.png"
            with Image.open(io.BytesIO(photos)) as im, Image.open(io.BytesIO(z.read(mask_name))) as mask:
                im.load()
                assert im.size==mask.size==(item["width"],item["height"])
                # Palette masks store indices. For RGB masks count any nonzero channel.
                values = mask.getextrema()
                nonempty = any(v[1]>0 for v in values) if isinstance(values[0],tuple) else values[1]>0
            annotations = by_image[item["id"]]
            for ann in annotations:
                x,y,w,h=ann["bbox"]
                assert min(x,y)>=0 and min(w,h)>0 and x+w<=item["width"] and y+h<=item["height"]
                assert ann["area"]>0 and by_class[ann["category_id"]]==label.split(". ",1)[1]
            clean = label.startswith("0.")
            valid = (not nonempty and not annotations) if clean else (nonempty and bool(annotations))
            digest = hashlib.sha256(photos).hexdigest()
            data.append(dict(split=split,file_name=str(relative),fabric=fabric,label=label,annotation_count=len(annotations),
                             nonempty_mask=int(nonempty),consistent=int(valid),sha256=digest,
                             history_exact_match=int(digest in historical),verified_specimen=""))
    assert sum(n.endswith(".jpg") for n in files) == len(data)
    assert sum(n.endswith(".png") for n in files) == len(data)
assert len(data)==10836
with (here/"stitchingnet_seg_file_audit.csv").open("w",encoding="utf8",newline="") as stream:
    w=csv.DictWriter(stream,fieldnames=data[0])
    w.writeheader()
    w.writerows(data)
print("Label totals:",Counter(row["label"] for row in data))
print("Test totals:",Counter(row["label"] for row in data if row["split"]=="test"))
print("Problem labels:",Counter(row["label"] for row in data if not row["consistent"]))
print("Historical exact matches:",sum(row["history_exact_match"] for row in data))
print("Unique byte hashes:",len({row["sha256"] for row in data}))
print("Fabric/condition blocks across all three splits:",sum(len(v)==3 for v in groups.values()),"/",len(groups))
print("Photo metadata:",tuple(item))

