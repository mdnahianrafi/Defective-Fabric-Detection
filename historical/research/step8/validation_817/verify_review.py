import json,csv,hashlib
from pathlib import Path
from PIL import Image
from collections import Counter
def rows(f):
    return list(csv.DictReader(open(f,encoding='utf-8-sig')))
ref=json.load(open('../../step7/evaluation_lock/manifest_v2.json'))
base=Path('../../..')/ref['source_roots']['local_dataset']
import sys
updated='--v2' in sys.argv
confirmed={'P12','P13','P18','P26'} if updated else set()
data=json.load(open('step_8_17_review_v2.json' if updated else 'step_8_17_review.json'))
key=rows('review_key.csv')
prior=rows('../combined_816/manifest.csv')+rows('../pilot_02/manifest.csv')
assert data['step']=='8.17' and len(data['answers'])==len(key)==28
for k in ('unit','sha256','id'):
    assert len({r[k] for r in key})==28
out=[]
types=Counter()
for r,a in zip(key,data['answers']):
    p=base/r['path']
    assert r['id']==a['id'] and r['sha256']==a['sha256']==hashlib.sha256(p.read_bytes()).hexdigest()
    assert r['path'] not in ref['fit_and_tuning_exclusions']['local_paths']
    assert all(r['unit']!=x.get('unit') and r['sha256']!=x['sha256'] for x in prior)
    with Image.open(p) as im:
        w,h=im.size
    assert (w,h)==(a['width'],a['height'])
    boxes=a['boxes']
    assert a['decision']==('Visible defects' if boxes else 'No visible defect')
    assert len({tuple(b['xyxy']) for b in boxes})==len(boxes)
    for b in boxes:
        x,y,X,Y=b['xyxy']
        assert 0<=x<X<=w and 0<=y<Y<=h
        types[b['type']]+=1
    status='candidate' if (r['folder_hint']=='stain')==bool(boxes) else 'hold'
    if a['id'] in confirmed:
        assert not boxes
        status='confirmed_negative'
    out.append(dict(id=a['id'],unit=r['unit'],sha256=r['sha256'],decision=a['decision'],boxes=len(boxes),status=status))
print(types,Counter((r['status'],r['decision']) for r in out),[r['id'] for r in out if r['status']=='hold'])
with open('review_audit_v2.csv' if updated else 'review_audit.csv','w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
