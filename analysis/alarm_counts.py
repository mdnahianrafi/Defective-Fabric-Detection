"""Rebuild descriptive alarm counts without training or inference."""
import csv,json
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[1]/'evidence'
study=root/'study3'
dest=root/'external'
refs=json.loads((study/'reference.json').read_bytes())['items']
with (study/'photos.csv').open() as f:
    check={(r['run'],r['case']):int(r['flagged']) for r in csv.DictReader(f)}
data=[]
def collect(run,group,actual,pred):
    data.append((run,group,int(actual),int(pred)))
for folder in sorted(study.glob('*/predictions.json')):
    run=folder.parent.name
    pred=json.loads(folder.read_bytes())
    assert len(pred)==len(refs)==80
    for r in refs:
        alarm=any(b['score']>=.25 for b in pred[r['case']])
        assert check[run,r['case']]==alarm
        collect(run,r['split'],bool(r['boxes']),alarm)
assert len(data)==800
for prefix,n in [('local',124),('knit',40)]:
    ids=None
    for m in ('yolo','faster','rf'):
        path=dest/f'{prefix}_{m}.jsonl'
        records=[json.loads(line) for line in path.read_text().splitlines()]
        assert len(records)==n, (n,len(records))
        selection=json.loads((dest/f"{prefix}_selection.json").read_text())
        assert [[r[k] for k in ('source','label','name','sha256')] for r in records]==selection
        hashes=[r['sha256'] for r in records]
        assert len(set(hashes))==n and (ids is None or ids==hashes)
        ids=hashes
        for r in records:
            assert all(b['score']>=.25 for b in r['detections'])
            collect(r['run'],r['source']+' '+r['label'],r['label'] not in ('0. Normal','empty'),bool(r['detections']))
counts=Counter(data)
with (dest/'alarm_counts.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['run','panel','positive','photos','flagged'])
    for k in sorted(set(r[:3] for r in data)):
        yes=counts[k+(1,)]
        w.writerow([*k,yes+counts[k+(0,)],yes])
        if '20261213' in k[0]:print(k[0].split('_')[0],k[0].split('_')[-1],*k[1:],yes,yes+counts[k+(0,)])
