"""Extend 8.21E without moving existing photos. Run with assertions enabled."""
import csv,json,sys,hashlib
from pathlib import Path
from collections import Counter
from PIL import Image
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'eligibility_821g'))
import audit as g
if not __debug__:raise RuntimeError('Assertions required')
def save(name,items):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
g.run()
pool=g.read('cv_821e/folds_3.csv')
eligible=g.read('eligibility_821g/eligibility.csv')
add,=[r for r in eligible if r['proposed_role']=='train']
assert add['case']=='F0200' and add['target']=='sewing_error'
assert len(pool)==212 and {r['case'] for r in pool}=={k for k,v in g.a.items() if v['role']=='train'}-{'Q02'}
for r in pool:
    a=g.a[r['case']]
    assert all(str(a[k])==r[k] for k in ['source','path','group','sha256','width','height','target','unit'])
    assert json.loads(r['xyxy'])==json.loads(a['xyxy'])
folds=['1','2','3']
sizes=Counter(r['held_fold'] for r in pool)
sewing=Counter(r['held_fold'] for r in pool if r['target']=='sewing_error')
dest=min(folds,key=lambda i:(sewing[i],sizes[i],i))
extra={k:add[k] for k in pool[0] if k in add}
extra.update(held_fold=dest,component=add['group'],unit=add['group'],role='train',reason='8.21G corrected stitching, prior pilot exposure')
pool.append(extra)
excluded=[r for r in g.alloc if r['role'].startswith('val') or r['case']=='Q02']+[r for r in eligible if r!=add]
forbidden=g.blocked|{r['group'] for r in excluded}
hashes=set(g.ex['exact_image_sha256'])|{r['sha256'] for r in excluded}|{r['sha256'] for r in g.inv if r['group'] in g.blocked}
pixels=set()
for r in pool:
    c=g.component(r['group'])
    assert min(c)==r['component'] and not c&forbidden,r['case']
    p=g.base/r['path']
    assert r['path'] not in g.ex['local_paths'] and g.digest(p)==r['sha256'] and r['sha256'] not in hashes
    with Image.open(p) as im:
        w,h=im.size
        assert (w,h)==(int(r['width']),int(r['height']))
        pixels.add(hashlib.sha256(im.convert('RGB').tobytes()).digest())
    boxes=json.loads(r['xyxy'])
    assert bool(boxes)==(r['target']!='no visible target')
    assert all(0<=x<u<=w and 0<=y<v<=h for x,y,u,v in boxes),r['case']
assert len(pixels)==213 and len({r['component'] for r in pool})==206
for field in ['case','path','sha256']:assert len({r[field] for r in pool})==213
summary=[]
labels=['hole','sewing_error','broken_button','visible_stain','no visible target']
for i in folds:
    train=[r for r in pool if r['held_fold']!=i]
    held=[r for r in pool if r['held_fold']==i]
    assert (len(train),len(held))==(142,71)
    for key in ['component','unit','group','sha256','case']:
        assert not {r[key] for r in train}&{r[key] for r in held}
    for name,data in [('train',train),('held',held)]:
        counts=Counter(r['target'] for r in data)
        assert set(counts)==set(labels)
        if name=='held':assert counts['hole']==1 and counts['sewing_error']==2
        summary.append(dict(fold=i,split=name,photos=len(data),groups=len({r['component'] for r in data}),boxes=sum(len(json.loads(r['xyxy'])) for r in data),**{k:counts[k] for k in labels},**Counter(r['source'] for r in data)))
        save(f'fold_{i}_{name}.csv',[dict(r,role=name) for r in data])
save('folds_3.csv',sorted(pool,key=lambda r:(r['held_fold'],r['case'])))
save('counts.csv',summary)
files=['folds_3.csv','counts.csv']+[f'fold_{i}_{s}.csv' for i in folds for s in ('train','held')]
(D/'checksums.json').write_text(json.dumps({n:g.digest(D/n) for n in files},indent=2))
print((D/'counts.csv').read_text())

