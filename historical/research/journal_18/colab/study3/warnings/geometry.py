from screen import *
import cv2
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
def load(k):
    with Image.open(PHOTOS/data[k]['path']) as im:
        im=ImageOps.exif_transpose(im).convert('L')
        im.thumbnail((512,512))
        tile=np.array(im.resize((48,48)),np.float32)
        tile=(tile-tile.mean())/max(1,tile.std())
        small=np.array([np.rot90(u,n).flatten() for u in [tile,tile[:,::-1]] for n in range(4)])
        gray=cv2.createCLAHE(2,(8,8)).apply(np.array(im))
        sift=cv2.SIFT_create(nfeatures=180,contrastThreshold=.009)
        views=[]
        for arr in ([gray,gray[:,::-1]] if k in cases else [gray]):
            points,desc=sift.detectAndCompute(arr,None)
            views.append((np.float32([p.pt for p in points]),desc))
        return (small,views)
def compare(row):
    a,b=row['case'],row['guard']
    arr,views=cache[a]
    ref,[(right,rd)]=cache[b]
    corr=float((arr*ref[0]).mean(axis=1).max())
    best=(0,0,0,0)
    if rd is not None and len(rd)>=2:
        for m,(left,ld) in enumerate(views):
            if ld is None or len(ld)<4: continue
            good={}
            for x,y in cv2.BFMatcher().knnMatch(ld,rd,k=2):
                if x.distance<.75*y.distance:
                    good[tuple(right[x.trainIdx])]=left[x.queryIdx]
            if len(good)<4: continue
            p,q=np.float32(list(good.values())),np.float32(list(good))
            mat,mask=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=3.5)
            if mat is None:continue
            pts=p[mask.ravel()>0]
            span=round(float(np.linalg.norm(np.ptp(pts,axis=0))),1)
            best=max(best,(len(pts),span,len(good),m))
    return dict(**row,inliers=best[0],span=best[1],matches=best[2],mirror=best[3],corr=round(corr,4))
if __name__=='__main__':
    rows=read(HERE/'screen.csv')
    ids=sorted({r[key] for r in rows for key in ['case','guard']})
    with ThreadPoolExecutor(4) as pool:
        cache=dict(zip(ids,pool.map(load,ids)))
        print('images',len(cache),flush=True)
        output=list(pool.map(compare,rows))
    save('geometry.csv',output)
    print(Counter(x['inliers'] for x in output).most_common(12))
    print('strong',sum(r['inliers']>=6 or r['corr']>=.85 for r in output))
