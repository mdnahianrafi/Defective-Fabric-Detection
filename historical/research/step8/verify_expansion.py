"""Check both allocations and the exported development package without fitting."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from collections import Counter
import json

here = Path(__file__).resolve().parent
out = here / "expanded"


def paths(items):
    return {r["path"] for r in items}


def groups(items):
    return {r["group"] for r in items}


def verify():
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    data = json.loads((out/"assignments.json").read_bytes())
    original = json.loads((here/"initial_positive_only/assignments.json").read_bytes())
    manifest = json.loads((here.parent/"step7/evaluation_lock/manifest_v2.json").read_bytes())
    exclusions = manifest["fit_and_tuning_exclusions"]
    blocks = json.loads((out/"optional_blocks.json").read_bytes())
    common = data["shared"]
    val = data["validation"]
    challenge = data["score_A"] + data["score_B"]
    both = data["relative_A"] + data["relative_B"]
    all_rows = common + val + challenge + both
    assert len(paths(all_rows)) == len({r['sha256'] for r in all_rows}) == len(all_rows)
    assert not groups(all_rows).intersection(exclusions["groups"])
    assert not paths(all_rows).intersection(exclusions["local_paths"])
    assert not {r["sha256"] for r in all_rows}.intersection(exclusions["exact_image_sha256"])
    assert len(groups(common+val))==len(common+val)
    assert groups(common+val).isdisjoint(groups(challenge+both))
    assert len(groups(challenge))==len(groups(both))==len(challenge)==len(both)==40
    for k in ("shared","validation"):
        assert paths([r for r in data[k] if 0 in r["class_ids"]])==paths(original[k])
    assert len(blocks)==4
    lookup = {r["path"]:r for r in all_rows}
    for arm in "AB":
        rel = data["relative_"+arm]
        score = data["score_"+arm]
        train = data["train_"+arm]
        assert groups(rel)==groups(score)
        assert paths(train)==paths(common+rel) and len(train)==len(common)+20
        for k in ("relative_"+arm,"score_"+arm):
            assert paths(data[k])==paths(original[k])
            assert Counter(p for b in blocks for p in b[k])==Counter(paths(data[k]))
        for block in blocks:
            r = block["relative_"+arm]
            s = block["score_"+arm]
            assert len(r)==len(s)==5
            assert groups([lookup[p] for p in r])==groups([lookup[p] for p in s])
    assert paths(data["train_A"]) & paths(data["train_B"]) == paths(common)
    with ZipFile(out/"islam_multiclass_pilot.zip") as z:
        names = json.loads(z.read("classes.json"))
        assert names == json.loads((out/"summary.json").read_bytes())["classes"]
        compile(z.read("pilot.py"),"pilot.py","exec")
        expected = {"classes.json","pilot.py"}
        for key,split in [("shared","train"),("validation","val")]:
            for row in data[key]:
                h = row["sha256"]
                image = f"images/{split}/{h}.jpg"
                labels = f"labels/{split}/{h}.txt"
                expected.update([image,labels])
                assert sha256(z.read(image)).hexdigest()==h
                lines = z.read(labels).decode().splitlines()
                assert len(lines)==len(row["boxes"])==len(row["class_ids"])>0
                for line,cls,ref in zip(lines,row["class_ids"],row["boxes"]):
                    c,x,y,w,hgt = map(float,line.split())
                    assert c==cls and 0<=c<len(names)
                    restored = [(x-w/2)*640,(y-hgt/2)*640,(x+w/2)*640,(y+hgt/2)*640]
                    assert max(abs(a-b) for a,b in zip(restored,ref))<1e-6
        assert set(z.namelist())==expected and len(z.namelist())==len(expected)
    print("Both paired allocations, lock exclusions and all exported labels verified.")
    print("Pilot images",len(common+val),"boxes",sum(len(r["boxes"]) for r in common+val))
    files = ["assignments.json","summary.json","optional_blocks.json","auxiliary_holds.json","islam_multiclass_pilot.zip"]
    (out/"checksums.sha256").write_text("".join(f"{sha256((out/f).read_bytes()).hexdigest()}  {f}\n" for f in files))


if __name__=="__main__":
    verify()
