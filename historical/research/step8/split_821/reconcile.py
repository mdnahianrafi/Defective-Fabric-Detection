"""Combine only pending decisions, preserve originals and audit the full queue."""
from screen import D,rows,save
from collections import Counter
import json,subprocess,sys
if not __debug__: raise RuntimeError('Enable checks')
def archive(p,raw):
    if p.exists():
        assert p.read_bytes()==raw,p
    else:
        p.write_bytes(raw)
src=D/'step_8_21_pending_review.json'
raw=(src if src.exists() else __import__('pathlib').Path.home()/'Downloads'/src.name).read_bytes()
d=json.loads(raw)
assert d['step']=='8.21 pending' and len(d['answers'])==2
extra={r['id']:r for r in d['answers']}
assert set(extra)=={'W156','W174'}
merged={}
for n,k in [(7,'W156'),(8,'W174')]:
    original=json.loads((D/f'step_8_21_0{n}_partial.json').read_bytes())
    i,=[i for i,r in enumerate(original['answers']) if r['decision']=='Pending']
    old=original['answers'][i]
    assert old['id']==k and all(old[f]==extra[k][f] for f in ('sha256','width','height'))
    assert extra[k]['decision']!='Pending'
    original['answers'][i]=extra[k]
    merged[n]=original
archive(src,raw)
for n,data in merged.items():
    archive(D/f'step_8_21_0{n}_review.json',json.dumps(data,indent=2).encode())
allrows=[]
for n in range(1,10):
    subprocess.run([sys.executable,str(D/'verify_batch.py'),str(n)],check=True,stdout=subprocess.DEVNULL)
    batch=rows(D/f'batch_0{n}_audit.csv')
    print(n,len(batch),sum(int(r['count']) for r in batch))
    allrows.extend(batch)
assert len(allrows)==198
for f in ('case','group','path','sha256'):
    ids={r[f] for r in allrows}
    assert len(ids)==198 and ids=={r[f] for r in rows(D/'queue.csv') if r['status']=='unlabeled'}
for r in allrows:
    if r['case']=='W038':r['status']='hold for second box confirmation'
print(Counter(r['decision'] for r in allrows),Counter(b['type'] for r in allrows for b in json.loads(r['boxes'])),Counter(r['status'] for r in allrows))
save('reviewed_198.csv',allrows)
