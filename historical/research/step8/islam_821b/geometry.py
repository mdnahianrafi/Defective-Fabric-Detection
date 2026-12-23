"""Screen unmarked representatives without reading reserved images."""
from pathlib import Path
import sys,cv2,csv,json,numpy as np,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'split_821'))
from screen import base,inv,rows,ref
a=rows(D/'groups.csv')
c={r['group']:r['representative'] for r in a if r['route']=='variant or other link' and r['hint'] in ('Hole','Sewing_error','Button_hike')}
files=rows(D/'files.csv')
anchors={r['group']:r['path'] for r in files if r['pilot_file']}
for r in json.loads((D.parent/'split_821/release_1/allocation.json').read_bytes()):
    if r['source']=='Islam':anchors[r['group']]=r['path']
assert not set(c)&set(anchors)
cv2.setNumThreads(4)
cv2.setRNGSeed(821)
features={}
sift=cv2.SIFT_create(nfeatures=300,contrastThreshold=.006)
for g,p in {**c,**anchors}.items():
    assert inv[p]['status'] not in ('protected','paired reserve')
    assert p not in ref['fit_and_tuning_exclusions']['local_paths']
    assert hashlib.sha256((base/p).read_bytes()).hexdigest()==inv[p]['sha256']
    im=cv2.imread(str(base/p),0)
    pts,desc=sift.detectAndCompute(cv2.createCLAHE(2.0).apply(im),None)
    assert len(pts)>=4
    features[g]=np.float32([pt.pt for pt in pts]),desc
bf=cv2.BFMatcher()
with (D/'geometry.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['group','other','kind','matches','inliers'])
    for i,g in enumerate(c):
        x,u=features[g]
        for h in list(c)[i+1:]+list(anchors):
            y,v=features[h]
            good={m.trainIdx:m.queryIdx for m,n in bf.knnMatch(u,v,k=2) if m.distance<.75*n.distance}
            count=0
            if len(good)>=4:
                mat,mask=cv2.estimateAffinePartial2D(x[list(good.values())],y[list(good)],ransacReprojThreshold=4)
                if mat is not None:count=int(mask.sum())
            w.writerow([g,h,'prior' if h in anchors else 'peer',len(good),count])
print(len(c),len(anchors))
