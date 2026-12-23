"""Verify a provisional Pathirana stain family using the current review records."""
import csv
import hashlib
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
JOURNAL = HERE.parent
ROOT = JOURNAL.parent.parent / "Dataset Images" / "Dataset_for_Model"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    with (HERE / name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    ids = ("J2858", "J2574", "J2572")
    proposed = {r["case"]:r for r in read(JOURNAL/"scene_check/proposed_additions.csv")}
    responses = json.loads((JOURNAL/"review_results/Pathirana_review.json").read_bytes())
    reviews = {r["id"]:r for r in responses["answers"]}
    reserved = json.loads((JOURNAL.parent/"step7/evaluation_lock/manifest_v2.json").read_bytes())
    exclusions = {r["sha256"] for r in reserved["items"]+read(JOURNAL/"dispute_hold.csv")+
                  read(JOURNAL.parent/"step8/reconciliation_821m/fold_full_held.csv")}
    cv2.setNumThreads(2)
    cv2.setRNGSeed(821)
    detector = cv2.SIFT_create(nfeatures=240,contrastThreshold=.006)
    clahe = cv2.createCLAHE(2.0)
    features = {}
    records = []
    for case in ids:
        item = proposed[case]
        review = reviews[case]
        assert item["sha256"] == review["sha256"] and item["sha256"] not in exclusions
        raw = (ROOT/item["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == item["sha256"]
        original = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
        assert original.shape == (review["height"],review["width"])
        scale = 800/max(original.shape)
        image = cv2.resize(original,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        points,desc = detector.detectAndCompute(clahe.apply(image),None)
        features[case] = np.float32([pt.pt for pt in points]),desc,scale
        assert review["decision"] == "Visible defects" and not review["assisted"]
        assert review["boxes"] and all(b["type"]=="Stain" for b in review["boxes"])
        records.append(dict(family="Pathirana-stain-01",case=case,path=item["path"],sha256=item["sha256"],
            evidence="matched photo" if case!="J2572" else "possible relative",
            stain_boxes=len(review["boxes"]),role="development family review",split=""))

    metrics = []
    for a,b in itertools.permutations(ids,2):
        ap,ad,scale_a = features[a]
        bp,bd,scale_b = features[b]
        pairs = cv2.BFMatcher().knnMatch(ad,bd,k=2)
        good = {m.trainIdx:m.queryIdx for m,n in pairs if m.distance<.75*n.distance}
        transform, mask = (cv2.estimateAffinePartial2D(ap[list(good.values())],bp[list(good)],
                           ransacReprojThreshold=4) if len(good)>=4 else (None,None))
        count = int(mask.sum()) if transform is not None else 0
        projected = []
        if count>=6:
            for box in reviews[a]["boxes"]:
                x,y,u,v = box["xyxy"]
                point = transform@np.array([(x+u)*.5*scale_a,(y+v)*.5*scale_a,1.0])
                projected.append([round(float(z)/scale_b,1) for z in point])
        metrics.append(dict(photo=a,neighbor=b,matches=len(good),inliers=count,
            projected_source_box_centers=json.dumps(projected)))
    counts={(r["photo"],r["neighbor"]):r["inliers"] for r in metrics}
    assert min(counts[ids[0],ids[1]],counts[ids[1],ids[0]])>=6
    save("stain_family.csv",records)
    save("stain_pair_evidence.csv",metrics)
    print(counts)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
