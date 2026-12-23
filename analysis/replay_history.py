"""Reproduce the core historical count checks without photo files."""
from collections import Counter
import csv
import json
from pathlib import Path

from metrics import hits

root = Path(__file__).resolve().parents[1] / "evidence"
def table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))

history = table(root / "audit/exposure.csv")
staged = table(root / "audit/staged.csv")
original = [r["sha256"] for r in history if r["local"] == "1"]
all_hashes = set(original) | {r["hash"] for r in staged}
reserved = {r["sha256"]:r["v2"] for r in history if r["reserved"]}
assert (len(original), len(set(original)), len(all_hashes)) == (5928, 5921, 6061)
assert len(reserved)==128 and sum("train" in value for value in reserved.values())==43
assert sum("predicted" in value for value in reserved.values())==85
print("Provenance: 5,928 paths; 6,061 distinct hashes incl. staged strips; 43 fitting and 85 scoring roles among 128 references.")

p = root / "pilots"
refs = json.loads((p / "references.json").read_bytes())
for arm, expected in [("A", (26,1,39,3)), ("B", (22,1,32,0))]:
    pred = json.loads((p / f"{arm}_predictions.json").read_bytes())
    assert set(pred) == {r["case"] for r in refs}
    c = Counter()
    for r in refs:
        boxes = sorted((b for b in pred[r["case"]] if b["score"] >= .25), key=lambda b:-b["score"])
        if r["source"] == "Liu":
            c["liu_false_alarms"] += bool(boxes)
        elif r["boxes"]:
            c["stain_flagged"] += bool(boxes)
            c["box_hits"] += sum(hits(r, boxes))
        else:
            c["pathirana_false_alarms"] += bool(boxes)
    order = ("stain_flagged","pathirana_false_alarms","box_hits","liu_false_alarms")
    assert tuple(c[k] for k in order) == expected, c
    print(f"Pilot {arm}: {dict(c)}")
