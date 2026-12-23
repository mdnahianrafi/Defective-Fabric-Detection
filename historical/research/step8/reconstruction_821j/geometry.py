from graph import *
import cv2,numpy as np
# Prioritize all new development photos clearing the strict historical graph.
options={}
for j,r in enumerate(I,1):
 k=r['group']
 if cache[k] & reserve or k in g.blocked:continue
 if k in known and (k not in train or orig[k]['path']==r['path']):continue
 if k not in train and k in hard|direct:continue
 options[f'J{j:04d}']=r
if __name__=='__main__':
 cv2.setNumThreads(4)
 cv2.setRNGSeed(821)
 cases=dict(options)
 cases.update({r['case']:by[r['path']] for r in pool+g.alloc+g.candidates})
 cases.update({f'VJ{i}':r for i,r in enumerate(I) if r['group'] in pilot})
 assert not any(r['group'] in g.blocked for r in cases.values())
 features={}
 sift=cv2.SIFT_create(nfeatures=240,contrastThreshold=.006)
 for k,r in cases.items():
    im=cv2.imread(str(g.base/r['path']),0)
    small=cv2.resize(im,None,fx=800/max(im.shape),fy=800/max(im.shape),interpolation=cv2.INTER_AREA)
    pts,desc=sift.detectAndCompute(cv2.createCLAHE(2.0).apply(small),None)
    assert len(pts)>=4,k
    features[k]=np.float32([pt.pt for pt in pts]),desc
 result=[]
 matcher=cv2.BFMatcher()
 for i,a in enumerate(options):
    x,u=features[a]
    for b in list(features)[i+1:]:
        if cases[a]['source']!=cases[b]['source']:continue
        y,v=features[b]
        good={m.trainIdx:m.queryIdx for m,n in matcher.knnMatch(u,v,k=2) if m.distance<.75*n.distance}
        count=0
        if len(good)>=4:
            mat,mask=cv2.estimateAffinePartial2D(x[list(good.values())],y[list(good)],ransacReprojThreshold=4)
            count=int(mask.sum()) if mat is not None else 0
        result.append(dict(a=a,b=b,group_a=cases[a]['group'],group_b=cases[b]['group'],matches=len(good),inliers=count))
 save('pairs.csv',result)
 print(len(options),len(result),sum(r['inliers']>=6 for r in result))
