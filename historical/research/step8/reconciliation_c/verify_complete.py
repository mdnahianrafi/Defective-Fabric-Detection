"""Verify the completed review and append only unassigned development candidates."""
import csv, hashlib, json
from collections import Counter
from pathlib import Path
from PIL import Image

D = Path(__file__).resolve().parent
root = D.parents[1]

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def save(name, records):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

if not __debug__:
    raise RuntimeError('Enable checks')
file = D/'step_8_6c_review.json'
assert sha(file)=='cda02adf83258f9a88a03012666c24e1db3b9976ac334c49963e6b7a401b62a9'
lock = root/'step7/evaluation_lock/manifest_v2.json'
assert sha(lock)==read(root/'methodology/multiclass_v1/protocol.json')['reference_sha256']
ref=read(lock)
base=root.parent/ref['source_roots']['local_dataset']
e=ref['fit_and_tuning_exclusions']
inv={x['path']:x for x in rows(root/'step2/provisional_groups.csv')}
reserved={inv[p]['pixel_sha256'] for p in e['local_paths'] if p in inv}
data=read(file)
key=rows(D/'review_key.csv')
partial=read(D/'partial_01.json')['answers']
assert data['step']=='8.6C' and len(data['answers'])==len(key)==12
assert partial[:7]==data['answers'][:7]
assert sha(D/'partial_links.csv')=='df9f9f9363487f5920ce7760b4cc82f35f7eb2e40c5cc6d6fa00053c4ec9001a'
links=rows(D/'partial_links.csv')
assert len(links)==380 and max(int(x['inliers']) for x in links)==3
options=rows(D/'development_options.csv')
audit=[]
for i,(k,a,b) in enumerate(zip(key,data['answers'],partial),1):
    p=k['path']
    assert k['id']==a['id']==b['id']==f'C{i:02}'
    assert sha(base/p)==inv[p]['sha256']==a['sha256']==k['sha256']==b['sha256']
    assert p not in e['local_paths'] and k['group'] not in e['groups']
    assert a['sha256'] not in e['exact_image_sha256'] and inv[p]['pixel_sha256'] not in reserved
    with Image.open(base/p) as im:
        assert im.size==(a['width'],a['height'])==(int(k['width']),int(k['height']))
    boxes=[]
    edges=0
    for box in a['boxes']:
        x,y,r,s=box['xyxy']
        assert all(type(v)==int for v in box['xyxy']) and 0<=x<r<=a['width'] and 0<=y<s<=a['height']
        assert box['type']==('Tear' if i==4 else 'Stain') and box['xyxy'] not in boxes
        boxes.append(box['xyxy'])
        edges+=int(x==0 or y==0 or r==a['width'] or s==a['height'])
    assert a['decision']==('Visible defects' if boxes else 'No visible defect')
    label='tear' if i==4 else 'stain_candidate' if boxes else 'reviewed_negative'
    hold={2:'folder disagreement',4:'tear versus source hole'}.get(i,'')
    audit.append(dict(case=k['id'],origin=k['origin'],label=label,boxes=len(boxes),edge_boxes=edges,hold=hold,authorized_for_fit='no'))
    if not hold:
        options.append(dict(case=k['id'],group=k['group'],path=p,label=label,role='unassigned',authorized_for_fit='no'))
assert len(options)==len({x['group'] for x in options})==len({inv[x['path']]['pixel_sha256'] for x in options})==107
assert all(x['authorized_for_fit']=='no' for x in options)
save('completed_audit.csv',audit)
save('updated_options.csv',options)
print(Counter(x['label'] for x in audit),sum(x['boxes'] for x in audit))
print(Counter(x['label'] for x in options),Counter(x['role'] for x in options))
