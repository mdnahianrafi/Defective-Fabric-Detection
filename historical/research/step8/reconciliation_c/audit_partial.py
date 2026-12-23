"""Audit the archived partial export and build a standalone resume page."""
from pathlib import Path
import csv,json,hashlib
from itertools import combinations
import cv2
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,data):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
def iou(a,b):
    x,y,r,s=a
    u,v,m,n=b
    area=max(0,min(r,m)-max(x,u))*max(0,min(s,n)-max(y,v))
    return area/((r-x)*(s-y)+(m-u)*(n-v)-area)


if not __debug__:
    raise RuntimeError('Enable checks')
root=D.parents[1]
lock=root/'step7/evaluation_lock/manifest_v2.json'
assert sha(lock)==read(root/'methodology/multiclass_v1/protocol.json')['reference_sha256']
base=root.parent/read(lock)['source_roots']['local_dataset']
file=D/'partial_01.json'
assert sha(file)=='02bd008ca81a2919e28c7c3f5da99a02c2456a10ec7a07cb171f3762e54d6f85'
data=read(file)
key=rows(D/'review_key.csv')
B=D.parent/'recovery'
prev={a['id']:a for a in read(B/'step_8_6b_review.json')['answers']}
pilot=read(D.parent/'expanded/assignments.json')['validation'][38]
photos={x['group']:(x['case'],x['path']) for x in rows(B/'candidates.csv') if x['source']=='Pathirana'}
photos.update({x['group']:(x['case'],x['path']) for x in rows(B/'batch_review.csv')})
assert data['step']=='8.6C' and len(data['answers'])==len(key)==12
audit=[]
for i,(k,a) in enumerate(zip(key,data['answers'])):
    p=k['path']
    assert k['id']==a['id']==f'C{i+1:02}' and a['sha256']==k['sha256']==sha(base/p)
    with Image.open(base/p) as im:
        assert im.size==(a['width'],a['height'])==(int(k['width']),int(k['height']))
    boxes=[]
    for b in a['boxes']:
        x,y,r,s=b['xyxy']
        assert all(type(v)==int for v in b['xyxy']) and 0<=x<r<=a['width'] and 0<=y<s<=a['height']
        assert b['type']==('Tear' if i==3 else 'Stain') and b['xyxy'] not in boxes
        boxes.append(b['xyxy'])
    assert a['decision']==('Visible defects' if boxes else 'No visible defect' if i==1 else 'Pending')
    old=[]
    if k['origin'] in prev:
        orig=prev[k['origin']]
        assert orig['sha256']==a['sha256']
        old=[b['xyxy'] for b in orig['boxes']]
    elif k['origin']=='V039':
        assert pilot['path']==p
        old=pilot['boxes']
    else:
        assert k['group'] not in photos
        photos[k['group']]=(a['id'],p)
    scores=[round(max(iou(b,z) for z in boxes),3) for b in old]
    audit.append(dict(case=a['id'],origin=k['origin'],decision=a['decision'],types=' '.join(b['type'] for b in a['boxes']),previous_best_iou=scores,authorized_for_fit='no'))
assert len(photos)==52 and [x['case'] for x in audit if x['decision']=='Pending']==['C08','C09','C10','C11','C12']
save('partial_audit.csv',audit)
print([x['previous_best_iou'] for x in audit[:4]])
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
    if not (a.startswith('C') or b.startswith('C')):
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

assert len(links)==380
save('partial_links.csv',links)
print(max(x['inliers'] for x in links),[x for x in links if x['inliers']>=8])
html=(D/'REVIEW.html').read_text(encoding='utf8')
start=html.rindex('\nshow(0)')
assert 'step_8_6c_review.json' in html and all(x['sha256'] in html for x in key)
html=html[:start]+'\nanswers='+json.dumps(data['answers']).replace('<',r'\u003c')+';show(7)'+html[start+8:]
(D/'RESUME.html').write_text(html,encoding='utf8')
