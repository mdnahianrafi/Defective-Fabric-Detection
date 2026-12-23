from review import *
import cv2
cv2.setNumThreads(3)
sets=[('T099 T100 T101 T102','R038'),('T096 T097 T098','R058'),('T068 T069 T070','R049'),('T083 T084 T085','R064 R066 R067 R068')]
reverse={v:k for k,v in ids.items()}
@lru_cache(None)
def descriptors(k):
    with Image.open(PHOTOS/data[k]['path']) as im:
        im=ImageOps.autocontrast(im.convert('L'))
        arr=np.array(im)
        desc=[]
        for im2 in [arr,arr[:,::-1]]:
            points,features=cv2.SIFT_create(nfeatures=850,contrastThreshold=.008).detectAndCompute(im2,None)
            desc.append((np.float32([p.pt for p in points]),features))
        return desc
def originals(code):
    return [k for k in groups[reverse[code]] if 'augmented' not in data[k]['path']]
results=[]
for j,(aa,bb) in enumerate(sets):
    codes=(aa+' '+bb).split()
    sheet=Image.new('L',(4*300,320*((len(codes)+3)//4)),15)
    for i,code in enumerate(codes):
        k=originals(code)[0]
        with Image.open(PHOTOS/data[k]['path']) as im:
            x,y=i%4*300,i//4*320
            sheet.paste(ImageOps.contain(im.convert('L'),(298,298)),(x,y))
            ImageDraw.Draw(sheet).text((x,y+299),code+' '+k,fill=255)
    sheet.save(HERE/f'detail{j}.jpg',quality=94)
    for a,b in product(aa.split(),bb.split()):
        high=0
        for u,v in product(originals(a),originals(b)):
            q,qd=descriptors(v)[0]
            for m,(p,pd) in enumerate(descriptors(u)):
                matches={tuple(q[x.trainIdx]):p[x.queryIdx] for x,y in cv2.BFMatcher().knnMatch(pd,qd,k=2) if x.distance<.72*y.distance}
                n=0
                if len(matches)>=4:
                    _,mask=cv2.estimateAffinePartial2D(np.float32(list(matches.values())),np.float32(list(matches)),method=cv2.RANSAC,ransacReprojThreshold=3)
                    if mask is not None:n=int(mask.sum())
                results.append(dict(code=a,guard=b,case=u,neighbor=v,mirror=m,inliers=n))
                high=max(high,n)
        print(a,b,high)
save('close.csv',results)
