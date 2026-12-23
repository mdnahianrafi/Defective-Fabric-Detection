"""Recheck the historical Pathirana panel against the proposed journal inputs."""
import csv
import hashlib
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"scene_check"))
from links import A, G, J, OUT, PHOTOS, R, S, bad, by_path, excluded, inv, read
sys.path.insert(0,str(S))
from similarity import orientations


def save(name, rows, fields=None):
    with (HERE/name).open("w",encoding="utf8",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def panel():
    old = S/"matched_818"
    raw = (old/"validation.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == json.loads(
        (old/"lock.json").read_bytes())["validation.json"]
    key = {r["id"]:r for r in read(S/"validation_817/review_key.csv")}
    version = json.loads((S/"validation_817/step_8_17_review_v2.json").read_bytes())
    submitted = {r["id"]:r for r in version["answers"]}
    assert len(key) == len(submitted) == 28
    samples = []
    for r in json.loads(raw):
        answer = submitted[r["id"]]
        k = key[r["id"]]
        assert all(r[f]==answer[f] for f in ("sha256","width","height","decision","boxes"))
        assert k["sha256"]==r["sha256"] and k["unit"]==r["unit"]
        assert r["decision"] in ("No visible defect","Visible defects") and bool(r["boxes"])==(r["decision"]=="Visible defects")
        for box in r["boxes"]:
            a,b,c,d = box["xyxy"]
            assert box["type"]=="Stain" and 0<=a<c<=r["width"] and 0<=b<d<=r["height"]
        path = k["path"]
        group = by_path[path]
        assert group not in bad and r["sha256"] not in excluded
        with Image.open(PHOTOS/path) as image:
            image.load()
            assert image.size == (r["width"],r["height"]) and image.getexif().get(274,1)==1
        assert hashlib.sha256((PHOTOS/path).read_bytes()).hexdigest()==r["sha256"]
        samples.append(dict(case=r["id"],path=path,sha256=r["sha256"],unit=r["unit"],group=group,
            source="Pathirana",width=r["width"],height=r["height"],
            target="visible_stain" if r["boxes"] else "background",
            xyxy=json.dumps([b["xyxy"] for b in r["boxes"]])))
    assert Counter(r["target"] for r in samples)=={"background":18,"visible_stain":10}
    assert sum(len(json.loads(r["xyxy"])) for r in samples)==20
    assert len({r["group"] for r in samples})==len({r["unit"] for r in samples})==28
    return samples


def pool():
    return read(J/"candidate_review.csv")+read(OUT/"proposed_additions.csv")


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    samples = panel()
    proposal = pool()
    inventory = {r["path"]:r for r in inv}
    old_features = [json.loads(s) for s in (R/"step2/image_features.jsonl").read_text(
        encoding="utf8").splitlines()]
    features = {r["path"]:r for r in old_features}
    assert len(set(r["sha256"] for r in proposal+samples))==1079
    assert len({features[r["path"]]["pixel_sha256"] for r in samples})==28
    assert not {features[r["path"]]["pixel_sha256"] for r in samples} & {
        features[r["path"]]["pixel_sha256"] for r in proposal if r["path"] in features}
    set_a = {r["path"]:r["case"] for r in samples}
    set_b = {r["path"]:r["case"] for r in proposal}
    fingerprint = []
    for r in samples:
        values = orientations(PHOTOS/r["path"])
        assert values[0] == int(features[r["path"]]["phash"],16)
        for f in old_features:
            p = f["path"]
            if p == r["path"]:
                continue
            distance = min((n^int(f["phash"],16)).bit_count() for n in values)
            if distance<=12:
                group = by_path[p]
                fingerprint.append(dict(case=r["case"],neighbor=p,group=group,
                    distance=distance,guarded=int(group in bad),candidate=set_b.get(p,""),
                    panel=set_a.get(p,"")))
    save("fingerprint_links.csv",fingerprint,
         ["case","neighbor","group","distance","guarded","candidate","panel"])

    cv2.setNumThreads(4)
    cv2.setRNGSeed(821)
    sift = cv2.SIFT_create(nfeatures=300,contrastThreshold=.006)
    clahe = cv2.createCLAHE(2.0)
    matcher = cv2.BFMatcher()
    def encode(r):
        gray = cv2.imread(str(PHOTOS/r["path"]),cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Unreadable development file {r['path']}")
        scale = 800/max(gray.shape)
        small = cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        pts,desc = sift.detectAndCompute(clahe.apply(small),None)
        return np.float32([pt.pt for pt in pts]),desc

    gallery = {r["path"]:encode(inventory[r["path"]]) for r in proposal if r["source"]=="Pathirana"}
    probes = {r["path"]:encode(r) for r in samples}
    comparisons = []
    for a,b in itertools.chain(itertools.product(probes,gallery),itertools.combinations(probes,2)):
        x,u = probes[a]
        y,v = (gallery if b in gallery else probes)[b]
        good = {}
        count = 0
        if u is not None and v is not None and len(v)>=2:
            good = {m.trainIdx:m.queryIdx for m,n in matcher.knnMatch(u,v,k=2) if m.distance<.75*n.distance}
        if len(good)>=4:
            mat,mask = cv2.estimateAffinePartial2D(x[list(good.values())],y[list(good)],
                                                   ransacReprojThreshold=4)
            if mat is not None:
                count = int(mask.sum())
        comparisons.append(dict(case=set_a[a],neighbor=b,group=by_path[b],matches=len(good),
            inliers=count,candidate=set_b.get(b,""),panel=set_a.get(b,"")))
    save("scene_comparisons.csv",comparisons)
    save("historical_references.csv",samples)
    for r in fingerprint:
        print("hash",r["case"],r["distance"],r["guarded"],r["candidate"],r["panel"],r["neighbor"])
    for r in comparisons:
        if r["inliers"]>=6:
            print("features",r["case"],r["inliers"],r["candidate"],r["panel"],r["neighbor"])
    print(len(samples),"panel",len(gallery),"training reference photos",len(comparisons),"scene comparisons")


if __name__=="__main__":
    main()
