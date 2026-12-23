"""Development-only geometric similarity triage. A flag is not a duplicate decision."""
from pathlib import Path
import csv,json,hashlib,cv2,numpy as np
D=Path(__file__).resolve().parent
S=D.parent
A=S/'scale_820'
R=S.parent
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,items):
    with (D/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
assert __debug__
lock=R/'step7/evaluation_lock/manifest_v2.json'
assert hashlib.sha256(lock.read_bytes()).hexdigest()==json.loads((R/'methodology/multiclass_v1/protocol.json').read_bytes())['reference_sha256']
ref=json.loads(lock.read_bytes())
base=R.parent/ref['source_roots']['local_dataset']
inv={r['path']:r for r in rows(A/'inventory.csv')}
cases={r['reviewed_case']:r for r in inv.values() if r['reviewed_case']}
cases.update({r['id']:inv[r['path']] for r in rows(A/'review_key.csv')})
queue=rows(A/'pathirana_queue.csv')
cases.update({f'W{i:03}':inv[r['path']] for i,r in enumerate(queue,1)})
assert len(cases)==len({r['sha256'] for r in cases.values()})==324
assert all(r['status'] not in ('protected','paired reserve') and r['path'] not in ref['fit_and_tuning_exclusions']['local_paths'] for r in cases.values())
if __name__=='__main__':
    cv2.setNumThreads(4)
    cv2.setRNGSeed(821)
    features={}
    sift=cv2.SIFT_create(nfeatures=240,contrastThreshold=.006)
    info=[]
    for k,r in cases.items():
        p=base/r['path']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
        im=cv2.imread(str(p),0)
        h,w=im.shape
        scale=800/max(h,w)
        small=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        pts,desc=sift.detectAndCompute(cv2.createCLAHE(2.0).apply(small),None)
        assert len(pts)>=4,k
        features[k]=np.float32([pt.pt for pt in pts]),desc
        info.append(dict(case=k,width=w,height=h,keypoints=len(pts),sha256=r['sha256']))
    save('images.csv',info)
    matcher=cv2.BFMatcher()
    result=[]
    for i,a in enumerate(features):
        x,u=features[a]
        for b in list(features)[i+1:]:
            y,v=features[b]
            matches=[m for m,n in matcher.knnMatch(u,v,k=2) if m.distance<.75*n.distance]
            good={m.trainIdx:m.queryIdx for m in matches}
            count=0
            if len(good)>=4:
                mat,mask=cv2.estimateAffinePartial2D(x[list(good.values())],y[list(good)],ransacReprojThreshold=4)
                count=int(mask.sum()) if mat is not None else 0
            result.append(dict(a=a,b=b,matches=len(good),inliers=count))
    save('pairs.csv',result)
    print(len(result),sorted(result,key=lambda x:-x['inliers'])[:6])
