"""Screen for shared image regions across the development photographs."""
import csv, json, hashlib, cv2, numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
V=D.parent/'validation_817'
C=D.parent/'combined_816'
def rows(p):
    return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def inputs():
    ref=json.loads((D.parents[1]/'step7/evaluation_lock/manifest_v2.json').read_bytes())
    base=D.parents[2]/ref['source_roots']['local_dataset']
    return {r['id']:base/r['path'] for r in rows(V/'review_key.csv')}
if __name__=='__main__':
    cv2.setNumThreads(4)
    cv2.setRNGSeed(818)
    photos=inputs()
    prior={p.stem:p for p in (C/'dataset/images').glob('*/*')}
    assert len(photos)==28 and len(prior)==71
    features={}
    sift=cv2.SIFT_create(nfeatures=450,contrastThreshold=.006)
    for k,p in {**photos,**prior}.items():
        im=cv2.imread(str(p),0)
        scale=800/max(im.shape)
        small=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        pts,desc=sift.detectAndCompute(cv2.createCLAHE(2.0).apply(small),None)
        if len(pts)<10: print(k,len(pts))
        features[k]=np.float32([pt.pt for pt in pts]),desc
    print('minimum keypoints',min(len(v[0]) for v in features.values()),flush=True)
    matcher=cv2.BFMatcher()
    result=[]
    for i,a in enumerate(photos):
        x,u=features[a]
        for b in list(photos)[i+1:]+list(prior):
            y,v=features[b]
            matches=[m for m,n in matcher.knnMatch(u,v,k=2) if m.distance<.75*n.distance]
            good={m.trainIdx:m.queryIdx for m in matches}
            count=0
            if len(good)>=4:
                mat,mask=cv2.estimateAffinePartial2D(x[list(good.values())],y[list(good)],ransacReprojThreshold=4)
                count=int(mask.sum()) if mat is not None else 0
            result.append((a,b,len(good),count))
    with (D/'scene_pairs.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['a','b','matches','inliers'])
        w.writerows(result)
    print(len(result), sorted(result,key=lambda x:-x[-1])[:10])

