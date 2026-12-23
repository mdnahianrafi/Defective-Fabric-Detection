"""Exploratory cross-split local feature screen for the pilot's broken-button images."""
import csv
import json
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from check_validation import DATA, HERE

cv.setNumThreads(1)
cv.setRNGSeed(20261213)
a = json.loads((HERE.parent / 'assignments.json').read_bytes())
sift = cv.SIFT_create(nfeatures=900)
bf = cv.BFMatcher()


def features(im):
    points, desc = sift.detectAndCompute(im, None)
    return np.array([p.pt for p in points], dtype=np.float32), desc


def nearest(x, y):
    return {(m.queryIdx, m.trainIdx) for m, n in bf.knnMatch(x, y, k=2) if m.distance < .75*n.distance}


def compare(f, g):
    x, y = f[0], g[0]
    pairs = sorted(nearest(f[1], g[1]) & {(j,i) for i,j in nearest(g[1], f[1])})
    if len(pairs)<3:
        return 0, 0
    ix, iy = np.array(pairs).T
    _, mask = cv.estimateAffinePartial2D(x[ix], y[iy], ransacReprojThreshold=4)
    if mask is None:
        return 0, 0
    pts = np.unique(np.round(x[ix][mask.ravel()==1]), axis=0)
    area = cv.contourArea(cv.convexHull(pts)) if len(pts)>=3 else 0
    return len(pts), round(100*area/640**2,2)


def collect(data, split):
    for rec in a[split]:
        if 0 in rec['class_ids']:
            chunk = data.read('images/'+('train' if split=='shared' else 'val')+'/'+rec['sha256']+'.jpg')
            yield rec['path'].split('/')[-1].split('_')[1], cv.imdecode(np.frombuffer(chunk,np.uint8),0)


with ZipFile(DATA) as archive:
    train = {name:features(im) for name,im in collect(archive,'shared')}
    results = []
    for name,im in collect(archive,'validation'):
        options = [features(im),features(cv.flip(im,1))]
        for other,ref in train.items():
            score,area,flip = max((*compare(ft,ref),i) for i,ft in enumerate(options))
            results.append((name,other,score,area,flip))
results.sort(key=lambda t: (t[2],t[3]),reverse=True)
print(cv.__version__,len(results),results[:12])
with (HERE/'scene_matches.csv').open('w',newline='') as out:
    w=csv.writer(out)
    w.writerow(['val','train','distinct_inlier_points','val_hull_pct','reflected'])
    w.writerows(results)
