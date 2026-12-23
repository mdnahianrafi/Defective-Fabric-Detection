"""Build the expanded Islam allocation in step8/expanded using the original split."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile

from PIL import Image

from similarity import orientations

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
DEST = HERE / "expanded"
ORIGINAL = HERE / "initial_positive_only"
SEED = 20261213
CLASSES = ["Broken_button", "Button_hike", "Color_defect", "Foreign_yarn", "Hole", "Sewing_error"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, value):
    (DEST / name).write_bytes((json.dumps(value, indent=2, sort_keys=True)+"\n").encode())


def annotations():
    archive = next((RESEARCH / "step1/raw/islam").glob("*.zip"))
    assert digest(archive) == "7571b4bf09c8350798c9f26822394c298d44c568d512184e90ac1e994c302523"
    labels = defaultdict(list)
    with ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".json"):
                continue
            doc = json.loads(z.read(name))
            ids = {c["id"]: c["name"] for c in doc["categories"]}
            assert [ids[i] for i in range(1,7)] == CLASSES
            names = {im["id"]: im["file_name"] for im in doc["images"]}
            for a in doc["annotations"]:
                x,y,w,h = a["bbox"]
                box = [max(0,x), max(0,y), min(640,x+w), min(640,y+h)]
                assert box[0]<box[2] and box[1]<box[3] and 1<=a["category_id"]<=6
                member = name.split("/")[0]+"/"+names[a["image_id"]]
                labels[member].append((a["category_id"]-1,box))
    assert len(labels)==2443 and sum(map(len,labels.values()))==2815
    return labels


def main():
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    lock = RESEARCH/"step7/evaluation_lock/manifest_v2.json"
    assert digest(lock) == lock.with_suffix(".sha256").read_text().split()[0]
    manifest = json.loads(lock.read_bytes())
    base = RESEARCH.parent/manifest["source_roots"]["local_dataset"]
    e = manifest["fit_and_tuning_exclusions"]
    blocked = set(e["groups"])
    matches = rows(RESEARCH/"step5/islam_matches.csv")
    labels = annotations()
    features = {r["path"]:r for r in map(json.loads,(RESEARCH/"step2/image_features.jsonl").read_text().splitlines())}
    records = {}
    groups = defaultdict(list)
    for r in matches:
        path,g = r["path"],r["screened_group"]
        if (path in e["local_paths"] or r["sha256"] in e["exact_image_sha256"]
                or e["islam_capture_series"].lower() in path.lower()):
            blocked.add(g)
        groups[g].append(path)
        anns = labels[r["member"]]
        records[path] = dict(path=path,group=g,sha256=r["sha256"],
                             boxes=[b for _,b in anns],class_ids=[i for i,_ in anns])
    original = json.loads((ORIGINAL/"assignments.json").read_bytes())
    parts = {}
    for k in ["shared","validation","score_A","score_B","relative_A","relative_B"]:
        parts[k] = []
        for old in original[k]:
            item = records[old["path"]]
            assert all(item[key]==old[key] for key in ("sha256","boxes","group"))
            assert item["class_ids"] == [0] and item["group"] not in blocked
            parts[k].append(item)
    screened = {r["provisional_family"] for r in rows(RESEARCH/"step7/islam_pair_feasibility/candidate_pairs.csv")}
    held = json.loads((ORIGINAL/"similarity_holds.json").read_bytes())
    protected = blocked | screened | set(held) | {r["group"] for v in parts.values() for r in v}
    hashes = {p:int(features[p]["phash"],16) for p in records}
    guard = {p:h for p,h in hashes.items() if records[p]["group"] in protected}
    # Compare every variant in an auxiliary family, including unused variants.
    # A conflict holds the whole family. A low distance is a review flag.
    candidates = defaultdict(list)
    holds = {}
    for g in sorted(set(groups)-protected):
        paths = sorted(groups[g])
        ids = {i for p in paths for i in records[p]["class_ids"]}
        if len(ids)!=1 or 0 in ids or any(not records[p]["boxes"] for p in paths):
            holds[g] = "empty, mixed or target source labels"
            continue
        if any(re.match(r"IMG_(79[0-9]{2}|8[0-3][0-9]{2}|84[0-4][0-9])_",Path(p).name,re.I) for p in paths):
            holds[g] = "nearby target filename series"
            continue
        candidates[ids.pop()].append(g)

    rng = random.Random(SEED)
    # Choose one representative per family. Keep validation and training disjoint
    # even when an unused variant of either family triggers the distance rule.
    accepted = defaultdict(list)
    for cls, families in sorted(candidates.items()):
        rng.shuffle(families)
        for g in families:
            paths = sorted(groups[g])
            for p in paths:
                views = orientations(base/p)
                assert views[0]==hashes[p]
                match = next(((q,(h^other).bit_count()) for q,other in guard.items()
                              for h in views if (h^other).bit_count()<=12),None)
                if match:
                    holds[g] = [p,*match]
                    break
            else:
                accepted[cls].append(records[rng.choice(paths)])
                guard.update({p:hashes[p] for p in paths})

    for cls, items in sorted(accepted.items()):
        rng.shuffle(items)
        n = round(.2*len(items))
        assert 0<n<len(items)
        parts["validation"].extend(items[:n])
        parts["shared"].extend(items[n:])
    assert set(accepted)==set(range(1,6))
    seen = set()
    family_roles = {}
    for key,items in parts.items():
        for r in items:
            g,p = r["group"],r["path"]
            assert g not in blocked and g not in held
            assert (g in screened) == (key.startswith(("relative","score")))
            role = key.split("_")[-1]
            assert family_roles.setdefault(g,role)==role
            assert digest(base/p)==r["sha256"]==features[p]["sha256"]
            assert features[p]["pixel_sha256"] not in seen
            seen.add(features[p]["pixel_sha256"])
            with Image.open(base/p) as im:
                assert im.size==(640,640)
                im.load()
    for arm in "AB":
        relatives = parts["relative_"+arm]
        assert len(relatives)==len({r["group"] for r in relatives})==20
        assert [r["group"] for r in relatives]==[r["group"] for r in parts["score_"+arm]]
        parts["train_"+arm] = parts["shared"]+relatives

    # Optional lower-exposure design. Each model pair scores only its ten
    # assigned families. Both members of each size-matched stratum stay together.
    order = rng.sample(range(20),20)
    blocks = []
    for i in range(0,20,5):
        indices = order[i:i+5]
        block = {k:[parts[k][j]["path"] for j in indices]
                 for k in ("score_A","score_B","relative_A","relative_B")}
        blocks.append(block)
    for key in blocks[0]:
        assert sorted(p for b in blocks for p in b[key])==sorted(r["path"] for r in parts[key])
    DEST.mkdir(exist_ok=True)
    save("assignments.json",parts)
    save("optional_blocks.json",blocks)
    save("auxiliary_holds.json",holds)
    counts = {k:dict(Counter(CLASSES[r["class_ids"][0]] for r in v)) for k,v in parts.items()}
    save("summary.json",dict(seed=SEED,lock_sha256=digest(lock),classes=CLASSES,
                            original_sha256=digest(ORIGINAL/"assignments.json"),
                            images=counts,additional_holds=len(holds)))
    print(counts["shared"],counts["validation"],"additional holds",len(holds))
    print("Per arm",len(parts["train_A"]),"validation",len(parts["validation"]))


if __name__=="__main__":
    main()
