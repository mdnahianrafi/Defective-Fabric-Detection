"""Validate a Step 8.21 batch without assigning roles or changing source labels."""
from screen import D,base,rows,save,inv
from pathlib import Path
import json,hashlib,sys
from itertools import combinations
from collections import Counter
from PIL import Image
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
assert __debug__
batch=int(sys.argv[1])
assert 1<=batch<=9
tag=f'{batch:02}'
for path,h in json.loads((D/'snapshot.json').read_bytes()).items():
    assert sha(D/path)==h
src=D/f'step_8_21_{tag}_review.json'
download=Path.home()/'Downloads'/src.name
p=src if src.exists() else download
d=json.loads(p.read_bytes())
q=[r for r in rows(D/'queue.csv') if int(r['batch'])==batch and r['status']=='unlabeled']
assert d['step']==f'8.21 batch {tag}' and len(q)==len(d['answers'])==int(rows(D/'batches.csv')[batch-1]['images'])
old=rows(D/'proposal.csv')
for field in ('case','sha256','group'):
    ids={r[field] for r in q}
    assert len(ids)==len(q) and ids.isdisjoint(r[field] for r in old)
out=[]
sizes=[]
for r,a in zip(q,d['answers'],strict=True):
    k=r['case']
    path=base/r['path']
    assert k==a['id'] and sha(path)==r['sha256']==a['sha256']
    assert inv[r['path']]['linked_groups']=='0'
    with Image.open(path) as im:
        w,h=im.size
        assert (w,h)==(int(r['width']),int(r['height']))==(a['width'],a['height'])
        im.verify()
    boxes=a['boxes']
    if a['decision']=='Pending' and '--partial' in sys.argv:
        assert not boxes
        print('Pending',k)
        continue
    assert a['decision'] in ['Uncertain','Visible defects' if boxes else 'No visible defect']
    coords=[]
    for b in boxes:
        assert b['type'] in ('Stain','Hole','Broken button','Sewing error','Other')
        x,y,X,Y=b['xyxy']
        assert 0<=x<X<=w and 0<=y<Y<=h and b['xyxy'] not in coords
        coords.append(b['xyxy'])
        sizes.append((min(X-x,Y-y)*640/max(w,h),k))
    overlaps=[]
    for (x,y,X,Y),(u,v,U,V) in combinations(coords,2):
        inter=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v))
        overlaps.append(inter/((X-x)*(Y-y)+(U-u)*(V-v)-inter))
    hold=a['decision']=='Uncertain' or any(b['type']=='Other' for b in boxes)
    out.append(dict(**{f:r[f] for f in r if f!='status'},decision=a['decision'],boxes=json.dumps(boxes),count=len(boxes),max_iou=max(overlaps,default=0),notes=a['notes'],status='hold' if hold else 'reviewed unassigned'))
if len(out)!=len(q):
    src=D/f'step_8_21_{tag}_partial.json'
    tag+='_partial'
if not src.exists():src.write_bytes(p.read_bytes())
assert sha(src)==sha(p)
save(f'batch_{tag}_audit.csv',out)
print(sha(src),Counter(r['decision'] for r in out),Counter(b['type'] for a in d['answers'] for b in a['boxes']))
print('max overlap',max((r['max_iou'],r['case']) for r in out),'largest counts',sorted([(r['count'],r['case']) for r in out],reverse=True)[:3])
print('short sides at 640',min(sizes,default=None),sum(s<8 for s,k in sizes))
