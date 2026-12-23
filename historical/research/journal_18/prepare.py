"""Prepare review records only. No training, label updates or model imports."""
from collections import Counter
from pathlib import Path
import csv, hashlib, json, itertools
from PIL import Image

D = Path(__file__).resolve().parent
S = D.parent / 'step8'
A = S / 'independence_audit'
cfg = json.loads((D/'design.json').read_text(encoding='utf-8-sig'))
assert cfg['training_enabled'] is False

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def save(name,rows):
    with (D/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def keys(rows):
    return {r['sha256'] for r in rows}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

inputs=[D/'design.json',A/'training_review.csv',A/'exposure.csv',
        S/'reconciliation_821m/fold_full_train.csv', S/'experiment_b_split/liu_native_review.csv',
        S/'negatives_821l/liu_controls.csv',S.parent/'step2/image_features.jsonl']
_,ledger,exposure,original,native,controls,features=inputs
records=read(ledger)
disputes=S/'reconciliation_821m/sample_comparison.csv'
review=S/'audit_821r/review.csv'
ledger_all=S/'reconstruction_821j/any_defect_ledger.csv'
classes=S/'reconciliation_821m/classes.json'
inputs.extend([disputes,review,ledger_all,classes])
d=read(disputes)
units={r['unit'] for r in d}
assert len(d)==len(keys(d))==len(units)==30
held=[r for r in records if r['unit'] in units]
assert len(held)==152 and keys(d)<=keys(held)
assert keys(d)==keys(r for r in held if r['status']=='disputed')
save('dispute_hold.csv',held)
priority={r['sha256']:r['priority'] for r in read(review)}
core=[r for r in records if r['status'] in {'reviewed','archive','other provisional'}]
base={r['sha256']:r for r in read(original)}
liu=[r for r in read(native) if r['pool']=='Liu train candidate' and r['native_decision']=='visual clean']
assert keys(liu)==keys(r for r in records if r['status']=='Liu treatment')
assert len(keys(core))==len(core)==959 and len(keys(liu))==32
inventory=read(exposure)
blocked=[r for r in inventory if r['reserved'] or r['ab']=='evaluated']
excluded=keys(blocked)|keys(read(controls))
assert not excluded & (keys(core)|keys(liu))
assert not {r['group_id'] for r in blocked}&({base[h]['group'] for h in keys(core)}|{r['group'] for r in liu})
proposals=[]
for r in core+liu:
    h=r['sha256']
    x=base.get(h,r)
    common=h in base or '/lattice/' in x['path']
    proposals.append(dict(case=x.get('case',x.get('id')),sha256=h,source=r.get('source','Liu'),
        path=x['path'],unit=x.get('unit',x['group']),component=x.get('component',x['group']),
        target=x['target'],evidence=r.get('status','native visual clean'),
        priority=priority.get(h,""),warning=r.get('soft_hold','recheck'),proposed_use='shared' if common else 'diverse_only'))
assert Counter(r['proposed_use'] for r in proposals)=={'shared':976,'diverse_only':15}
assert keys(core)==set(base)-keys(held)
assert not {base[h]['group'] for h in keys(held)} & {base[h]['group'] for h in keys(core)}
assert not keys(proposals)&keys(held)
save('candidate_review.csv',proposals)
# Check native box geometry and candidate representations without writing trainer inputs.
labels=json.loads(classes.read_text())
boxes=[]
for r in core:
    x=base[r['sha256']]
    w,h=int(x['width']),int(x['height'])
    path=D.parents[1]/'Dataset Images/Dataset_for_Model'/x['path']
    assert digest(path)==x['sha256']
    with Image.open(path) as im:
        assert im.size==(w,h)
        im.verify()
    regions=json.loads(x['xyxy'])
    assert len(regions)==int(r['boxes']) and (not regions)==(x['target']=='background')
    for a,b,c,e in regions:
        assert 0<=a<c<=w and 0<=b<e<=h
        cat=labels.index(x['target'])
        cx,cy,bw,bh=(a+c)/(2*w),(b+e)/(2*h),(c-a)/w,(e-b)/h
        restored=[(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h]
        assert max(abs(i-j) for i,j in zip(restored,[a,b,c,e]))<1e-5
        boxes.append(dict(case=r['case'],target=x['target'],yolo_id=cat,cx=cx,cy=cy,nw=bw,nh=bh,
                          coco_id=cat+1,x=a,y=b,width=c-a,height=e-b,x2=c,y2=e))
assert len(boxes)==1193
save('box_crosswalk.csv',boxes)
# Identify opportunities beyond the original pilot without granting automatic admission.
already_used=set(base)|keys(r for r in inventory if r['ab']=='evaluated')
remaining=[r for r in read(ledger_all) if r['sha256'] not in already_used]
assert all(r['status']=='protected' for r in remaining if r['sha256'] in excluded)
assert len(remaining)==1776
save('outside_A.csv',remaining)
print(Counter((r['source'],r['status']) for r in remaining))

# Rank by a fixed hash without using predictions. Exclude duplicate files and close stored hashes.
counts=Counter(r['sha256'] for r in inventory)
ph={r['sha256']:int(r['phash'],16) for r in map(json.loads,features.read_text().splitlines())}
seen=[ph[h] for h in keys(proposals)|keys(read(controls))|keys(blocked) if h in ph]
seen_groups={r['group_id'] for r in inventory if r['screen'] or r['ab'] or r['reserved'] or r['sha256'] in excluded}
pool=[r for r in inventory if r['liu_screen_survivor']=='1' and '/lattice/' in r['path']
      and counts[r['sha256']]==1 and not r['screen'] and not r['ab'] and r['sha256'] not in excluded]
queue=[]
for r in sorted(pool,key=lambda r:hashlib.sha256(('journal18-v1|'+r['sha256']).encode()).digest()):
    v=ph[r['sha256']]
    if r['group_id'] in seen_groups or any((v^u).bit_count()<=12 for u in seen):
        continue
    path=D.parents[1]/'Dataset Images/Dataset_for_Model'/r['path']
    assert digest(path)==r['sha256']
    with Image.open(path) as im:
        width,height=im.size
        im.verify()
    queue.append(dict(rank=len(queue)+1,path=r['path'],sha256=r['sha256'],group=r['group_id'],
                      width=width,height=height,status='pending blind review'))
    seen.append(v)
    seen_groups.add(r['group_id'])
    if len(queue)==45:
        break
assert len(queue)==45 and not keys(queue)&keys(proposals)
save('lattice_queue.csv',queue)
runs=[]
for i,(model,seed) in enumerate(itertools.product(cfg['models'],cfg['seeds'])):
    order=cfg['arms'][::1 if i%2==0 else -1]
    for arm in order:
        runs.append(dict(run_id=f'{model}_{seed}_{arm}',pair=i+1,model=model,seed=seed,arm=arm,
            shared_candidates=976,contrast_slots=15,planned_before_validation=991,status='BLOCKED'))
assert len({r['run_id'] for r in runs})==18
assert all(Counter(r['arm'] for r in runs if r['model']==m)=={'baseline':3,'diverse':3} for m in cfg['models'])
save('runs.csv',runs)
print('18 blocked runs, 9 pairs, 976 shared candidates, 15 printed, 45 lattice review candidates.')
import base64
html=(D/'review_template.html').read_text(encoding='utf-8-sig')
items=[]
for r in queue:
    data=(D.parents[1]/'Dataset Images/Dataset_for_Model'/r['path']).read_bytes()
    items.append(dict(rank=r['rank'],sha256=r['sha256'],image=base64.b64encode(data).decode()))
(D/'Review.html').write_text(html.replace('__ITEMS__',json.dumps(items)),encoding='utf-8')
# Review queues only. The broader ceiling includes relatives and is never a split.
save('conditional_A_inventory.csv',[
    dict(case=x['case'],sha256=h,path=x['path'],target=x['target'],unit=x['unit'],
         status='sibling review required' if x['unit'] in units else 'candidate')
    for h,x in base.items() if h not in keys(d)])
support=[]
for label in labels+['background']:
    selected=[r for r in proposals if r['target']==label]
    support.append(dict(target=label,photos=len(selected),
        components=len({r['component'] for r in selected}),
        priority=sum(r['priority']=='first' for r in selected)))
save('class_support.csv',support)
inv=S/'reconstruction_821j/inventory.csv'
missing=keys(r for r in remaining if r['status']=='missing instance labels')
recover=[]
for r in read(inv):
    if r['sha256'] not in missing:
        continue
    risk='reserved link' if int(r['links_reserved']) else 'check group links' if int(r['linked_groups']) else 'check annotation history'
    recover.append(dict(path=r['path'],sha256=r['sha256'],group=r['group'],risk=risk,
        pilot_screen=next((x['screen'] for x in inventory if x['sha256']==r['sha256']),'')))
assert len(recover)==104 and not keys(recover)&keys(proposals)
save('pathirana_recovery.csv',recover)
inputs.append(inv)
save('input_hashes.csv',[dict(file=p.relative_to(D.parent).as_posix(),sha256=digest(p)) for p in inputs])
