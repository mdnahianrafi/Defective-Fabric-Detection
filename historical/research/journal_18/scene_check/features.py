"""Local geometry screen on unprotected Pathirana development files only."""
from links import *
import cv2
import numpy as np
sys.path.insert(0,str(S))
from similarity import orientations
cv2.setNumThreads(4)
cv2.setRNGSeed(821)
sift=cv2.SIFT_create(nfeatures=240,contrastThreshold=.006)
bf=cv2.BFMatcher()
clahe=cv2.createCLAHE(2.0)
features={}
known={x['path']:int(x['phash'],16) for x in map(json.loads,(R/'step2/image_features.jsonl').read_text().splitlines())}
locked=sorted(P&bad)
checks=[]
for g in sorted(P-bad):
    r=bygroup[g]
    assert r['sha256'] not in excluded
    p=PHOTOS/r['path']
    data=p.read_bytes()
    assert hashlib.sha256(data).hexdigest()==r['sha256']
    if g in query:
        values=orientations(p)
        assert values[0]==known[r['path']]
        dist,h=min((min((x^known[bygroup[k]['path']]).bit_count() for x in values),k) for k in locked)
        checks.append(dict(group=g,nearest=h,distance=dist))
    img=cv2.imdecode(np.frombuffer(data,np.uint8),0)
    scale=800/max(img.shape)
    small=cv2.resize(img,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    kp,desc=sift.detectAndCompute(clahe.apply(small),None)
    features[g]=np.float32([pt.pt for pt in kp]),desc
write('held_distance.csv',checks)
pairs=[]
for g in sorted(query):
    x,u=features[g]
    for h,(y,v) in features.items():
        if h==g:continue
        count=0
        good={}
        if u is not None and v is not None and len(v)>=2:
            good={m.trainIdx:m.queryIdx for m,n in bf.knnMatch(u,v,k=2) if m.distance<.75*n.distance}
        if len(good)>=4:
            mat,mask=cv2.estimateAffinePartial2D(x[list(good.values())],y[list(good)],ransacReprojThreshold=4)
            count=int(mask.sum()) if mat is not None else 0
        pairs.append(dict(a=g,b=h,photo=bygroup[g]['path'],neighbor=bygroup[h]['path'],keys_a=len(x),keys_b=len(y),matches=len(good),inliers=count))
write('geometry.csv',pairs)
print(len(features),len(pairs),Counter(x['inliers'] for x in pairs),min(x['distance'] for x in checks))

