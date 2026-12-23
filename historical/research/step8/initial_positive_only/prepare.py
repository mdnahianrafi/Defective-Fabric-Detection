"""Run from project root with Python 3.11+ and Pillow."""
import csv
import hashlib
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from PIL import Image

root = Path("research")
out = root / "step8"
pairdir = root / "step7/islam_pair_feasibility"
lock = root / "step7/evaluation_lock/manifest_v2.json"
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert digest(lock) == lock.with_suffix(".sha256").read_text().split()[0]
m = json.loads(lock.read_bytes())
e = m["fit_and_tuning_exclusions"]
base = Path(m["source_roots"]["local_dataset"])
rng = random.Random(20261213)

def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

boxes = defaultdict(list)
archive = next((root / "step1/raw/islam").glob("*.zip"))
assert digest(archive) == "7571b4bf09c8350798c9f26822394c298d44c568d512184e90ac1e994c302523"
with zipfile.ZipFile(archive) as z:
    for name in sorted(z.namelist()):
        if not name.endswith(".json"):
            continue
        data = json.loads(z.read(name))
        names = {i["id"]: i["file_name"] for i in data["images"]}
        assert any(c["id"] == 1 and c["name"] == "Broken_button" for c in data["categories"])
        for a in data["annotations"]:
            if a["category_id"] == 1:
                x,y,w,h = a["bbox"]
                boxes[name.split("/")[0]+"/"+names[a["image_id"]]].append(
                    [max(0,x),max(0,y),min(640,x+w),min(640,y+h)])

features = {r["path"]:r for r in map(json.loads,(root/"step2/image_features.jsonl").read_text().splitlines())}
groups = defaultdict(list)
by_path = {}
for r in rows(root/"step5/islam_matches.csv"):
    p,g = r["path"],r["screened_group"]
    if (p in e["local_paths"] or g in e["groups"] or r["sha256"] in e["exact_image_sha256"]
            or e["islam_capture_series"] in p or r["member"] not in boxes):
        continue
    assert digest(base/p) == r["sha256"] == features[p]["sha256"]
    with Image.open(base/p) as im:
        assert im.size == (640,640)
        im.load()
    b = boxes[r["member"]]
    assert all(0<=x<X<=640 and 0<=y<Y<=640 for x,y,X,Y in b)
    by_path[p] = dict(path=p,group=g,sha256=r["sha256"],boxes=b)
    groups[g].append(p)

screen = {r["provisional_family"] for r in rows(pairdir/"candidate_pairs.csv")}
pairs = []
for r in rows(pairdir/"provisional_40_pairs.csv"):
    a,b = rng.sample([r["candidate_image_a"],r["candidate_image_b"]],2)
    assert a in groups[r["provisional_family"]] and b in groups[r["provisional_family"]]
    assert features[a]["pixel_sha256"] != features[b]["pixel_sha256"]
    pairs.append((a,b))
assert len({by_path[a]["group"] for a,b in pairs}) == len(pairs) == 40

def balance_key(pair):
    bb = by_path[pair[0]]["boxes"]
    return len(bb),max((X-x)*(Y-y) for x,y,X,Y in bb)

pairs.sort(key=balance_key)
parts = defaultdict(list)
for i in range(0,40,2):
    for arm,(a,b) in zip(rng.sample("AB",2),pairs[i:i+2]):
        parts["score_"+arm].append(a)
        parts["relative_"+arm].append(b)

def close(a,b):
    return (int(features[a]["phash"],16)^int(features[b]["phash"],16)).bit_count() <= 12

protected = [p for g in screen for p in groups[g]]
protected += [r["path"] for r in m["items"] if r["cohort"]=="Islam"]
eligible = sorted(set(groups)-screen)
rng.shuffle(eligible)
held = {}
val = []
for g in eligible:
    conflict = next(((a,b) for a in groups[g] for b in protected+val if close(a,b)),None)
    if conflict:
        held[g] = conflict
    elif len({by_path[p]["group"] for p in val}) < round(len(eligible)*.2):
        val.extend(groups[g])
    else:
        parts["shared"].extend(groups[g])
parts["validation"] = val
print("candidate groups outside screen",len(eligible),"held",len(held))
for k,v in parts.items():
    print(k,len(v),len({by_path[p]["group"] for p in v}))
assert parts["shared"] and val
seen = {}
for k,paths in parts.items():
    for p in paths:
        for key in (features[p]["pixel_sha256"],by_path[p]["group"]):
            assert seen.setdefault(key,k[-1] if "_" in k else k) == (k[-1] if "_" in k else k)
for arm in "AB":
    parts["train_"+arm] = parts["shared"]+parts["relative_"+arm]
    assert len(parts["relative_"+arm])==20
    assert not set(parts["train_"+arm]) & set(val+parts["score_A"]+parts["score_B"])
result = {k:[by_path[p] for p in paths] for k,paths in parts.items()}
(out/"assignments.json").write_text(json.dumps(result,indent=2))
(out/"similarity_holds.json").write_text(json.dumps(held,indent=2))
