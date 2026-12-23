"""Inventory BDFD9 candidates without assigning held-out membership."""
from collections import Counter
import csv
import hashlib
import io
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
HISTORY = RESEARCH / "step8/independence_audit"
STAGED = RESEARCH / "step8/acquisition_e/staging/BDFD9_v3.zip"

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

historical = {row["sha256"] for row in read(HISTORY / "exposure.csv")}
historical.update(row["hash"] for row in read(HISTORY / "staged.csv"))
candidates = []
digests = set()
with zipfile.ZipFile(STAGED) as archive:
    folder = "BDFD9_v3"
    metadata = csv.DictReader(io.StringIO(archive.read(f"{folder}/dataset_metadata.csv").decode("utf-8-sig")))
    for row in metadata:
        image = row["filename"]
        prefix = f"{folder}/{row['split']}"
        with archive.open(f"{prefix}/images/{image}") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        assert sha not in digests
        digests.add(sha)
        objects = [line.split() for line in archive.read(f"{prefix}/labels/{Path(image).stem}.txt").decode().splitlines()]
        assert len(objects) == int(row["n_instances"])
        classes = Counter()
        for label, x, y, width, height in objects:
            assert 0 <= int(label) < 9
            assert all(0 <= float(value) <= 1 for value in (x, y, width, height))
            assert float(width) > 0 and float(height) > 0
            classes[int(label)] += 1
        for class_id, proposed in [(1, "hole"), (4, "visible_stain"), (None, "clean")]:
            if (class_id is None and not classes) or class_id in classes:
                candidates.append(dict(image=image, sha256=sha, candidate_class=proposed,
                                       source_split=row["split"], factory=row["factory_id"],
                                       publisher_group=row["group_id"], total_boxes=len(objects),
                                       class_boxes=classes[class_id], historical_exact_match=int(sha in historical),
                                       admitted="no"))
assert len(digests) == 1088 and not digests.intersection(historical)
with (HERE / "bdfd9_candidates.csv").open("w", encoding="utf8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=candidates[0])
    writer.writeheader()
    writer.writerows(candidates)
for category in ("hole", "visible_stain", "clean"):
    selected = [row for row in candidates if row["candidate_class"] == category]
    print(category, len(selected), sum(row["class_boxes"] for row in selected),
          Counter(row["factory"] for row in selected),
          Counter(row["source_split"] for row in selected),
          len({row["publisher_group"] for row in selected if row["publisher_group"]}))
print("Exact matches against", len(historical), "historical hashes:", len(digests & historical))
