import csv,json,hashlib,zipfile
from collections import Counter
from pathlib import Path
raw=Path('step_8_21m_review.json').read_bytes()
d=json.loads(raw)
key={r['id']:r for r in csv.DictReader(open('sample_key.csv'))}
train={r['case']:r for r in csv.DictReader(open('fold_full_train.csv'))}
assert d['step']=='8.21M' and len(d['answers'])==len(key)==30
assert {r['id'] for r in d['answers']}==set(key)
assert len({r['unit'] for r in key.values()})==30
def iou(a,b):
    area=lambda r:(r[2]-r[0])*(r[3]-r[1])
    overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return overlap/(area(a)+area(b)-overlap)
rows=[]
with zipfile.ZipFile('Fabric_Detection_821M.zip') as z:
 for r in d['answers']:
    k=key[r['id']]
    t=train[k['case']]
    assert r['sha256']==k['sha256']==t['sha256']==hashlib.sha256(z.read('pool/'+k['case']+'.jpg')).hexdigest()
    w,h=int(t['width']),int(t['height'])
    assert (r['width'],r['height'])==(w,h)
    assert r['decision'] in ('Visible defects','No visible defect','Uncertain')
    assert r['decision']=='Uncertain' or bool(r['boxes'])==(r['decision']=='Visible defects')
    old=json.loads(t['xyxy'])
    best=[]
    for b in r['boxes']:
        x,y,u,v=b['xyxy']
        assert 0<=x<u<=w and 0<=y<v<=h and b['type']
        best.append(round(max(iou(a,b['xyxy']) for a in old),4))
    rows.append(dict(**k,decision=r['decision'],types=';'.join(b['type'] for b in r['boxes']),archive_boxes=len(old),review_boxes=len(best),best_archive_ious=json.dumps(best),notes=r['notes']))
with open('sample_comparison.csv','w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(hashlib.sha256(raw).hexdigest())
print(Counter((r['target'],r['decision'],r['types']) for r in rows))
print(sum(r['review_boxes'] for r in rows),sum(v>=.5 for r in rows for v in json.loads(r['best_archive_ious'])))
