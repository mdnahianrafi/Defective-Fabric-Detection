import csv,json,hashlib,math
from pathlib import Path
from collections import defaultdict,Counter
from PIL import Image
D=Path(__file__).resolve().parent
def rows(p):
    return list(csv.DictReader((D/p).open(encoding='utf-8-sig')))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
if not __debug__: raise RuntimeError('Enable assertions')
file=D/'step_8_20_review.json'
src=file if file.exists() else Path.home()/'Downloads'/file.name
d=json.loads(src.read_bytes())
key=rows('review_key.csv')
assert d['step']=='8.20' and len(d['answers'])==len(key)==16
assert all(len({r[k] for r in key})==16 for k in ('id','group','sha256'))
lock=D.parents[1]/'step7/evaluation_lock/manifest_v2.json'
assert sha(lock)==json.loads((D.parents[1]/'methodology/multiclass_v1/protocol.json').read_bytes())['reference_sha256']
base=D.parents[2]/json.loads(lock.read_bytes())['source_roots']['local_dataset']
inv={r['path']:r for r in rows('inventory.csv')}
adj=defaultdict(set)
for e in rows('similarity.csv'):
    x,y=e['left'],e['right']
    adj[x].add(y)
    adj[y].add(x)
groups={r['group'] for r in key}
prior={r['group'] for r in inv.values() if r['status'] in ('protected','paired reserve','reviewed train','reviewed val')}
pilot={r['group'] for r in inv.values() if r['prior_pilot']}
holds=json.loads((D.parent/'expanded/auxiliary_holds.json').read_bytes())
labels={'Stain':'visible_stain','Hole':'hole','Broken button':'broken_button','Sewing error':'sewing_error','Other':'other'}
out=[]
for a,r in zip(d['answers'],key,strict=True):
    p=r['path']
    g=r['group']
    assert inv[p]['group']==g and inv[p]['status']=='similarity hold'
    assert a['id']==r['id'] and a['sha256']==r['sha256']==inv[p]['sha256']==sha(base/p)
    with Image.open(base/p) as im:
        w,h=im.size
        assert (w,h)==(a['width'],a['height'])
        im.verify()
    assert not (adj[g] & (groups|prior)) and g not in prior
    assert a['decision']==('Visible defects' if a['boxes'] else 'No visible defect')
    assert len(a['boxes'])<=1
    target='no visible target'
    for b in a['boxes']:
        target=labels[b['type']]
        x,y,X,Y=b['xyxy']
        assert 0<=x<X<=w and 0<=y<Y<=h
    seen={g}
    stack=[g]
    while stack:
        for j in adj[stack.pop()]-seen:
            stack.append(j)
            seen.add(j)
    status='scene review pending'
    if adj[g]&pilot: status='prior pilot link - keep out of independent validation'
    if isinstance(holds[g],str): status=holds[g]
    if 'augmented' in p.lower(): status='augmentation provenance hold'
    if target=='other': status='outside four targets'
    out.append(dict(id=a['id'],group=g,sha256=r['sha256'],source_hint=r['target'],reviewed=target,boxes=json.dumps(a['boxes']),notes=a['notes'],status=status,linked=len(adj[g]),direct_pilot_links=len(adj[g]&pilot),indirect_prior_groups=len(seen&prior),withhold_groups='|'.join(sorted(adj[g]))))
if not file.exists():file.write_bytes(src.read_bytes())
assert sha(file)==sha(src)
with (D/'review_audit.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
print(sha(file),Counter(r['reviewed'] for r in out))
print([(r['id'],r['reviewed'],r['indirect_prior_groups']) for r in out])
print(Counter(r['status'] for r in out))

