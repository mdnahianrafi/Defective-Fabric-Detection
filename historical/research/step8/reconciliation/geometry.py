"""Flag coherent point matches in development images. No group release or merge."""
from itertools import combinations
import cv2 as cv
import numpy as np
from evidence import HERE, ROOT, read, sha256, write

cv.setNumThreads(1)
cv.setRNGSeed(20261213)
sift = cv.SIFT_create(nfeatures=400)
bf = cv.BFMatcher()


def features(im, flip):
    kp, d = sift.detectAndCompute(cv.flip(im,1) if flip else im, None)
    xy = np.array([k.pt for k in kp], dtype=np.float32)
    if flip and len(xy):
        xy[:,0] = im.shape[1]-1-xy[:,0]
    return xy, d


def good(a,b):
    return {(m.queryIdx,m.trainIdx) for m,n in bf.knnMatch(a,b,k=2) if m.distance<.75*n.distance}


def outside(pts,boxes):
    mask = np.ones(len(pts),dtype=bool)
    for l,t,r,b in boxes:
        mask &= (pts[:,0]<l-10)|(pts[:,0]>r+10)|(pts[:,1]<t-10)|(pts[:,1]>b+10)
    return mask


def compare(a,b,flip):
    x,dx = a['features'][flip]
    y,dy = b['features'][0]
    empty = (0,0,0,0)
    if min(len(x),len(y))<3:
        return empty
    forward = good(dx,dy)
    if len(forward)<3:
        return empty
    pairs = sorted(forward & {(j,i) for i,j in good(dy,dx)})
    if len(pairs)<3:
        return empty
    ix,iy = np.asarray(pairs).T
    xx,yy = x[ix],y[iy]
    trans = xx.copy()
    if flip:
        trans[:,0] = 639-trans[:,0]
    mat, mask = cv.estimateAffinePartial2D(trans,yy,ransacReprojThreshold=4)
    if mat is None:
        return empty
    xx,yy = xx[mask.ravel()==1],yy[mask.ravel()==1]
    indices = np.unique(np.round(xx),axis=0,return_index=True)[1]
    xx,yy = xx[indices],yy[indices]
    ext = outside(xx,a['boxes']) & outside(yy,b['boxes'])
    area = cv.contourArea(cv.convexHull(xx)) if len(xx)>2 else 0.
    return len(xx),int(ext.sum()),round(100*area/640**2,2),round(np.linalg.norm(mat[:,0]).item(),3)


def main():
    if not __debug__:
        raise RuntimeError('Checks disabled')
    base = ROOT.parent/'Dataset Images/Dataset_for_Model'
    facts=read(HERE/'evidence.json')
    pilot=read(HERE.parent/'expanded/assignments.json')
    cases = {}
    for role,prefix in [('shared','T'),('validation','V')]:
        for i,r in enumerate(pilot[role],1):
            assert sha256((base/r['path']).read_bytes()).hexdigest()==r['sha256']
            cases[f'{prefix}{i:03}'] = dict(path=r['path'],group=r['group'],boxes=r['boxes'],hole=4 in r['class_ids'])
    for h in facts['holes']:
        cases[h['id']] = dict(path=h['rep'], group=h['group'], boxes=[b[1:] for b in h['boxes']],hole=True)
    assert len(set(v['group'] for v in cases.values()))==len(cases)==347
    for k,r in cases.items():
        im = cv.imdecode(np.frombuffer((base/r['path']).read_bytes(),np.uint8),0)
        assert im.shape==(640,640)
        r['features'] = [features(im,i) for i in (0,1)]
    pairs = {(v,t) for v in cases if v.startswith('V') for t in cases if t.startswith('T')}
    for i,j in combinations([k for k,c in cases.items() if c['hole']],2):
        if (j,i) not in pairs:
            pairs.add((i,j))
    out = []
    for i,j in sorted(pairs):
        a,b=cases[i],cases[j]
        n,m,area,scale,flip=max((*compare(a,b,f),f) for f in [False,True])
        out.append(dict(a=i,b=j,points=n,outside_boxes=m,area_percent=area,scale=scale,flip=int(flip)))
    out.sort(key=lambda r:(r['points'],r['outside_boxes']), reverse=True)
    write('geometry.csv',out)
    write('representatives.csv',[dict(id=k,group=r['group'],path=r['path'],source_hole=int(r['hole'])) for k,r in cases.items()])
    print(len(out),'pairs tested')


if __name__=='__main__':
    main()
