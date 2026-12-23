"""Validate the first 8.6B batch and preserve earlier candidate roles."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import csv, json, hashlib
import cv2
import numpy as np
from PIL import Image

D = Path(__file__).resolve().parent
root = D.parents[1]
def read(p):
    return json.loads(p.read_bytes())
def rows(name):
    with (D/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def save(name,data):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def iou(a,b):
    x,y,r,s=a
    u,v,m,n=b
    area=max(0,min(r,m)-max(x,u))*max(0,min(s,n)-max(y,v))
    return area/((r-x)*(s-y)+(m-u)*(n-v)-area)

if not __debug__:
    raise RuntimeError('Enable assertions')
file=D/'step_8_6b_review.json'
data=read(file)
lock=root/'step7/evaluation_lock/manifest_v2.json'
assert sha(lock)==read(root/'methodology/multiclass_v1/protocol.json')['reference_sha256']
ref=read(lock)
base=root.parent/ref['source_roots']['local_dataset']
e=ref['fit_and_tuning_exclusions']
inv={r['path']:r for r in rows('../../step2/provisional_groups.csv')}
excluded={inv[p]['pixel_sha256'] for p in e['local_paths'] if p in inv}
old=read(D.parent/'reconciliation/evidence.json')['review']
prior={x['group']:x for x in rows('candidates.csv') if x['source']=='Pathirana'}
key=rows('review_key.csv')
assert data['step']=='8.6B' and len(key)==len(data['answers'])==16
assert len({x['group'] for x in key})==len({x['id'] for x in key})==16
result=[]
for k,a in zip(key,data['answers']):
    p=k['path']
    g=k['group']
    assert k['id']==a['id'] and sha(base/p)==a['sha256']==k['sha256']==inv[p]['sha256']
    assert g not in e['groups'] and p not in e['local_paths'] and a['sha256'] not in e['exact_image_sha256']
    assert inv[p]['pixel_sha256'] not in excluded
    with Image.open(base/p) as im:
        assert im.size==(a['width'],a['height'])==(int(k['width']),int(k['height']))
    boxes=[]
    for b in a['boxes']:
        x,y,r,s=b['xyxy']
        assert all(type(v)==int for v in b['xyxy']) and 0<=x<r<=a['width'] and 0<=y<s<=a['height']
        assert b['type']=='Stain' and b['xyxy'] not in boxes
        boxes.append(b['xyxy'])
    assert a['decision']==('Visible defects' if boxes else 'No visible defect')
    previous=[]
    if k['origin']!='new':
        t=old[k['origin'][1:]]
        assert t['path']==p and t['group']==g and prior[g]['candidate']=='hold'
        previous=t['human']
    else:
        assert g not in prior
    scores=[max((iou(b[1:],z) for z in boxes),default=0) for b in previous]
    reason=''
    if not boxes and '/stain/' in p:
        reason='folder disagreement'
    elif previous and (len(previous)!=len(boxes) or min(scores)<.5):
        reason='instance or boundary disagreement'
    result.append(dict(case=k['id'],origin=k['origin'],group=g,path=p,decision=a['decision'],
        stain_boxes=len(boxes),old_types=' '.join(b[0] for b in previous),
        old_best_iou=' '.join(f'{v:.3f}' for v in scores),hold=reason,authorized_for_fit='no'))

# Screen the batch against other development photos only. Collapse repeat reviews.
photos={g:(x['case'],x['path']) for g,x in prior.items()}
photos.update({x['group']:(x['case'],x['path']) for x in result})
assert len(photos)==44 and len({inv[p]['pixel_sha256'] for _,p in photos.values()})==44
cv2.setRNGSeed(86)
sift=cv2.SIFT_create(nfeatures=600,contrastThreshold=.008)
features={}
for case,p in photos.values():
    im=cv2.imread(str(base/p),cv2.IMREAD_GRAYSCALE)
    scale=800/max(im.shape)
    kp,ds=sift.detectAndCompute(cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA),None)
    assert ds is not None and len(ds)>=2,case
    features[case]=(np.float32([z.pt for z in kp]),ds)
matcher=cv2.BFMatcher()
links=[]
for a,b in combinations(sorted(features),2):
    if not a.startswith('B'):
        continue
    u,f=features[a]
    v,h=features[b]
    matches=[m for m,n in matcher.knnMatch(f,h,k=2) if m.distance<.75*n.distance]
    reverse={m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(h,f,k=2) if m.distance<.75*n.distance}
    matches=[m for m in matches if reverse.get(m.trainIdx)==m.queryIdx]
    count=0
    if len(matches)>=3:
        _,mask=cv2.estimateAffinePartial2D(np.array([u[m.queryIdx] for m in matches]),
            np.array([v[m.trainIdx] for m in matches]),ransacReprojThreshold=3)
        count=int(mask.sum()) if mask is not None else 0
    links.append(dict(a=a,b=b,inliers=count))
    if count>=8:
        for x in result:
            if x['case'] in (a,b):
                x['hold']+=' scene link '+a+' '+b
assert len(links)==568
save('batch_links.csv',links)
save('batch_review.csv',result)
print(sha(file),sum(x['stain_boxes'] for x in result),Counter(x['decision'] for x in result))
print([(x['case'],x['old_best_iou'],x['hold']) for x in result if x['hold'] or x['old_types']])
print(max(x['inliers'] for x in links))


