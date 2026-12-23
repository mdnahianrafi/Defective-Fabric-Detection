"""Search available Islam images for geometric relatives of the two reviewed families."""
import hashlib

import cv2
import numpy as np

from check import A, HERE, PHOTOS, bad, excluded, inv, read, save


def main():
    cv2.setNumThreads(4)
    cv2.setRNGSeed(821)
    records = {r["case"]:r for r in read(A/"2_retained_pairs.csv")}
    cases = ("J1760","J1761","J1680","J1681")
    sift = cv2.SIFT_create(nfeatures=240,contrastThreshold=.006)
    clahe = cv2.createCLAHE(2.0)
    matcher = cv2.BFMatcher()
    eligible = [r for r in inv if r["source"]=="Islam" and
                r["group"] not in bad and r["sha256"] not in excluded]

    def describe(r):
        buffer = (PHOTOS/r["path"]).read_bytes()
        if hashlib.sha256(buffer).hexdigest() != r["sha256"]:
            raise ValueError(f"Changed source {r['path']}")
        gray = cv2.imdecode(np.frombuffer(buffer,np.uint8),cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Cannot decode {r['path']}")
        scale = 640/max(gray.shape)
        img = cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        points, desc = sift.detectAndCompute(clahe.apply(img),None)
        return np.float32([p.pt for p in points]),desc

    queries = {case:describe(records[case]) for case in cases}
    results = []
    for r in sorted(eligible,key=lambda x:x["path"]):
        pts, descriptors = describe(r)
        for case,(origin,query) in queries.items():
            reference = records[case]
            if reference["sha256"] == r["sha256"]:
                continue
            matches = []
            count = 0
            if query is not None and descriptors is not None and len(descriptors)>=2:
                pairs = matcher.knnMatch(query,descriptors,k=2)
                good = {a.trainIdx:a.queryIdx for a,b in pairs if a.distance < .75*b.distance}
                matches = list(good.items())
                if len(matches)>=4:
                    transform, mask = cv2.estimateAffinePartial2D(origin[list(good.values())],
                        pts[list(good)],ransacReprojThreshold=4)
                    if transform is not None:
                        count = int(mask.sum())
            results.append(dict(case=case,path=r["path"],group=r["group"],
                same_recorded_family=int(r["group"]==reference["group"]),
                matches=len(matches),inliers=count))
    assert len(results)==len(cases)*(len(eligible)-1)
    save("reviewed_family_geometry.csv",results)
    print(len(eligible),len(results))
    for r in results:
        if r["inliers"]>=6 or r["same_recorded_family"]:
            print(r["case"],r["path"],r["same_recorded_family"],r["inliers"])


if __name__ == "__main__":
    main()
