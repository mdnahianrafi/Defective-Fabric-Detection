from audit import *
import cv2,numpy as np
cases={r['case']:r for r in candidates}
cases.update({k:r for k,r in a.items() if r['role'].startswith('validation_')})
def save(name,items):
    with (D/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=items[0])
        writer.writeheader()
        writer.writerows(items)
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
    for i,a in enumerate(list(features)[:4]):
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
