"""Development-only registration of alternate photographs to inspect annotation coordinates."""
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

D=Path(__file__).resolve().parent
R=D.parent/'reconciliation'
BASE=D.parents[2]/'Dataset Images/Dataset_for_Model'
cv.setNumThreads(1)
cv.setRNGSeed(20261214)


def read(image):
    im=cv.imdecode(np.frombuffer((BASE/image).read_bytes(),np.uint8),0)
    assert im.shape==(640,640)
    return im


def fit(a,b):
    detector=cv.SIFT_create(nfeatures=2400)
    k,d=detector.detectAndCompute(b,None)
    candidates=[]
    for flip in (False,True):
        pts,src=detector.detectAndCompute(cv.flip(a,1) if flip else a,None)
        matcher=cv.BFMatcher()
        def good(x,y):
            return {(m.queryIdx,m.trainIdx) for m,n in matcher.knnMatch(x,y,k=2) if m.distance<.75*n.distance}
        pairs=sorted(good(src,d)&{(j,i) for i,j in good(d,src)})
        if len(pairs)<4:
            continue
        x=np.float32([pts[i].pt for i,_ in pairs])
        y=np.float32([k[j].pt for _,j in pairs])
        mat,mask=cv.estimateAffinePartial2D(x,y,ransacReprojThreshold=3)
        if mat is None:
            continue
        residual=np.linalg.norm(x@mat[:,:2].T+mat[:,2]-y,axis=1)
        keep=mask.ravel()==1
        points=np.unique(np.round(x[keep]),axis=0)
        coverage=cv.contourArea(cv.convexHull(points))/640**2
        if flip:
            mat=mat@np.array([[-1,0,639],[0,1,0],[0,0,1]])
        candidates.append(dict(points=len(points),area=round(coverage,4),median_px=round(float(np.median(residual[keep])),3),
                               matrix=mat.tolist()))
    return max(candidates,key=lambda z:z['points'])


def project(box,m):
    x,y,X,Y=box
    vertices=np.array([[x,y],[x,Y],[X,y],[X,Y]])-.5
    v=vertices@m[:,:2].T+m[:,2]+.5
    return np.round(np.clip(np.r_[v.min(0),v.max(0)],0,640),2).tolist()


def iou(a,b):
    w,h=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    area=lambda z:(z[2]-z[0])*(z[3]-z[1])
    return float(w*h/(area(a)+area(b)-w*h))


def main():
    pilot=json.loads((D.parent/'expanded/assignments.json').read_bytes())
    review=json.loads((R/'evidence.json').read_bytes())['review']
    output={}
    for case,role,idx in [('1017','shared',169),('1006','validation',40),('0214','validation',31)]:
        s=review[case]
        t=pilot[role][idx]
        assert t['group']==s['group']
        result=fit(read(s['path']),read(t['path']))
        for key in ['source_boxes','human']:
            projected=[project(b[1:],np.array(result['matrix'])) for b in s[key]]
            scores=[[round(iou(a,b),4) for b in t['boxes']] for a in projected]
            pairs=linear_sum_assignment(-np.array(scores)) if scores else ([],[])
            result[key]=dict(projected=projected,ious=scores,matched=[[int(i),int(j),scores[i][j]] for i,j in zip(*pairs)])
        output[case]=dict(**result,review=s['path'],pilot=t['path'],original=t['boxes'])
        print(case,result['points'],result['area'],result['median_px'],result['source_boxes']['ious'],result['human']['ious'])
    (D/'registration.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':
    main()
