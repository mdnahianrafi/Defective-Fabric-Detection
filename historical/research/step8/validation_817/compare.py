"""No fitting. Audit saved predictions and generate prospective matched exposure lists."""
import csv, json, sys, random
from collections import Counter
from pathlib import Path

D=Path(__file__).resolve().parent
S=D.parent
C=S/'combined_816'
sys.path.insert(0,str(C))
from train import sha
from ultralytics.utils.metrics import ap_per_class
import numpy as np

def rows(path):
    with path.open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))

def save(name,records):
    with (D/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

if not __debug__:
    raise RuntimeError('Enable checks')
env=json.loads((C/'run/environment.json').read_bytes())
assert sha(C/'combined_816.zip')==env['input_sha256']
assert sha(C/'manifest.csv')==sha(C/'dataset/manifest.csv')
manifest={r['case']:r for r in rows(C/'manifest.csv')}
train={k for k,r in manifest.items() if r['split']=='train'}
val=set(manifest)-train
assert len(train)==63 and len(val)==8
assert len({r['unit'] for r in manifest.values()})==59
assert {manifest[k]['unit'] for k in train}.isdisjoint(manifest[k]['unit'] for k in val)
assert len({manifest[k]['unit'] for k in val})==8
details=rows(C/'analysis/cases.csv')
scores=[]
for tag in ('last','earliest'):
    trace=json.loads((C/f'analysis/{tag}.json').read_bytes())
    assert set(trace)==val
    cases={x['case']:x for x in details if x['checkpoint']==tag and x['limit']=='300' and x['cutoff']=='0.25'}
    assert cases.keys()==val
    for omit in ['none']+sorted(val):
        ids=[k for k in trace if k!=omit]
        n=sum(int(cases[k]['refs']) for k in ids)
        tp=np.asarray([t for k in ids for t in trace[k]['tp']],dtype=bool)
        conf=np.array([b[4] for k in ids for b in trace[k]['raw']],dtype=np.float32)
        ap=ap_per_class(tp,conf,np.zeros(len(conf)),np.zeros(n))[5]
        hits=sum(int(cases[k]['hits']) for k in ids)
        neg=[k for k in ids if cases[k]['refs']=='0']
        scores.append(dict(checkpoint=tag,omit=omit,refs=n,AP50=ap[0,0],AP50_95=ap.mean(),
            hits025=hits,recall025=hits/n,negative_alarms025=sum(int(cases[k]['valid'])>0 for k in neg),negatives=len(neg)))
        if omit=='none':
            reported,=[r for r in rows(C/'analysis/validation_ap.csv') if r['source']=='All' and r['checkpoint']==tag]
            assert abs(ap.mean()-float(reported['AP50_95']))<1e-6
            assert abs(ap[0,0]-float(reported['AP50']))<1e-6
save('influence.csv',scores)
# Prospective local comparator: substitutions occupy exactly the same microbatch positions.
path=sorted(k for k in train if manifest[k]['source']=='Pathirana')
positive=[k for k in path if int(manifest[k]['boxes'])]
islam=sorted(train-set(path))
assert len(path)==28 and len(positive)==15 and len(islam)==35
schedule=[]
for seed in (20261215,20261216,20261217):
    rng=random.Random(seed)
    order=positive.copy()
    rng.shuffle(order)
    seen=Counter()
    for epoch in range(1,31):
        extra=[order[(j+(epoch-1)*35)%15] for j in range(35)]
        rng.shuffle(extra)
        pairs=[(k,k) for k in path]+list(zip(extra,islam))
        rng.shuffle(pairs)
        assert set(y for x,y in pairs)==train and len(pairs)==63
        assert all((int(manifest[x]['boxes'])>0)==(int(manifest[y]['boxes'])>0) for x,y in pairs)
        for i,(x,y) in enumerate(pairs):
            assert x in train and y in train and x in path
            seen[x]+=1
            schedule.append(dict(seed=seed,epoch=epoch,microbatch=i//4+1,slot=i%4+1,
                                 control=x,combined=y))
    assert {seen[k] for k in positive}=={100}
    assert {seen[k] for k in path if k not in positive}=={30}
save('proposed_pairs.csv',schedule)
print(len(schedule), 'paired slots')
print('sha256',sha(D/'proposed_pairs.csv'))
