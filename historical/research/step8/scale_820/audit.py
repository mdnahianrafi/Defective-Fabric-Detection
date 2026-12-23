"""Reconcile prior evidence. Metadata only for protected files. No model inputs changed."""
import csv, hashlib, json, runpy, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
S=D.parent
R=S.parent
a=runpy.run_path(str(S/'utilization_812/audit.py'))
rows,load,inv,base=(a[k] for k in ('rows','load','inv','base'))
def save(name,data):
    with (D/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
def group(p):
    return inv[p]['group_id']
def source(p):
    return a['source'][inv[p]['folder']]
restricted={group(p) for p in inv if a['protected'](inv[p])}
paired=a['pairs']
options=a['by_group']
old=load(S/'expanded/assignments.json')
oldval={group(r['path']) for r in old['validation']}
oldtrain={group(r['path']) for r in old['shared']}
review={r['group']:r for r in rows(S/'recovery/candidates.csv')}
prior={r['sha256']:r for r in rows(S/'combined_816/manifest.csv')}
for r in load(S/'matched_818/validation.json'):
    prior[r['sha256']]=dict(case=r['id'],split='val',unit=r['unit'],target='visible_stain' if r['boxes'] else 'no visible target',xyxy=json.dumps([b['xyxy'] for b in r['boxes']]))
assert len(prior)==99
known={p:prior[r['sha256']] for p,r in inv.items() if r['sha256'] in prior}
assert len(known)==99
train={group(p) for p,r in known.items() if r['split']=='train'}
val={group(p) for p,r in known.items() if r['split']=='val'}
assert not (train & val or (train|val)&(restricted|paired))
fresh={r['path'] for r in rows(S/'validation_817/candidate_inventory.csv')}-known.keys()
assert len(fresh)==217
raw=R/'step1/raw/islam'
members={r['member']:r for r in rows(R/'step5/islam_matches.csv')}
boxes=defaultdict(list)
labels={'Broken_button':'broken_button','Hole':'hole','Sewing_error':'sewing_error'}
seen=set()
with zipfile.ZipFile(raw/load(raw/'source_metadata.json')['filename']) as z:
    for split in ('train','valid','test'):
        d=json.loads(z.read(split+'/_annotations.coco.json'))
        cats={c['id']:c['name'] for c in d['categories']}
        images={i['id']:i for i in d['images']}
        for i in images.values():
            m=members[split+'/'+i['file_name']]
            assert m['sha256']==inv[m['path']]['sha256']
            seen.add(m['path'])
        for b in d['annotations']:
            i=images[b['image_id']]
            p=members[split+'/'+i['file_name']]['path']
            if group(p) in restricted|paired: continue
            x,y,w,h=b['bbox']
            assert w>0 and h>0
            xy=[x,y,x+w,y+h]
            ok=0<=x<x+w<=i['width'] and 0<=y<y+h<=i['height']
            boxes[p].append((cats[b['category_id']],xy,ok))
assert len(seen)==2468
paths=list(inv)
hashes=np.array([a['features'][p] for p in paths],dtype=np.uint64)
links=defaultdict(set)
edges={}
for p in paths:
    g=group(p)
    if source(p) not in ('Islam','Pathirana') or g in restricted|paired: continue
    assert hashlib.sha256((base/p).read_bytes()).hexdigest()==inv[p]['sha256']
    views=np.array(a['orientations'](base/p),dtype=np.uint64)
    assert views[0]==a['features'][p]
    distances=np.bitwise_count(views[:,None]^hashes).min(axis=0)
    for j in np.flatnonzero(distances<=12):
        h=group(paths[j])
        if h==g: continue
        links[g].add(h)
        links[h].add(g)
        key=tuple(sorted((g,h)))
        edges[key]=min(edges.get(key,64),int(distances[j]))
save('similarity.csv',[dict(left=g,right=h,distance=v) for (g,h),v in sorted(edges.items())])
ledger=[]
typed=[]
candidates=[]
for p,i in inv.items():
    g=group(p)
    src=source(p)
    r=known.get(p)
    near=links[g]
    conflict=near&(restricted|paired|val)
    rawtypes=sorted({b[0] for b in boxes[p]})
    targets=sorted({labels[t] for t in rawtypes if t in labels})
    if g in restricted: reason='protected'
    elif src=='Liu/FID': reason='texture only'
    elif src=='AITEX': reason='mask protocol'
    elif g in paired: reason='paired reserve'
    elif r:
        reason='reviewed '+r['split']
        xy=json.loads(r['xyxy'])
        typed.append(dict(case=r['case'],sha256=i['sha256'],source=src,role=r['split'],unit=r['unit'],target=r['target'],xyxy=json.dumps(xy)))
    elif g in val|train: reason='related to reviewed'
    elif p in fresh: reason='needs whole-photo review'
    elif src=='Pathirana': reason='other prior or similarity hold'
    elif g in a['holds']:
        reason='similarity hold'
    elif g in options: reason='other option or variant'
    elif g in a['past']: reason='other prior review'
    else: reason='unresolved'
    row=dict(source=src,path=p,sha256=i['sha256'],group=g,status=reason,
        source_labels='|'.join(rawtypes),mapped_hints='|'.join(targets),
        boundary_flags=sum(not b[2] for b in boxes[p]),prior_pilot='validation' if g in oldval else 'shared' if g in oldtrain else '',
        prior_hold=review.get(g,{}).get('hold_reason',''),linked_groups=len(near),
        links_reserved=len(near&(restricted|paired)),links_val=len(near&val),links_train=len(near&train),
        reviewed_case=r['case'] if r else '')
    ledger.append(row)
    if reason=='similarity hold' and len(rawtypes)==1 and targets and not row['boundary_flags'] and not conflict and g not in oldval:
        candidates.append(dict(group=g,target=targets[0],path=p,sha256=i['sha256'],linked_groups=len(near),
            linked_train=len(near&train),boxes_xyxy=json.dumps([b[1] for b in boxes[p]])))
assert len(ledger)==5928 and len(typed)==99
save('inventory.csv',ledger)
save('reviewed.csv',typed)
selected={}
for c in sorted(candidates,key=lambda c:('augmented' in c['path'].lower(),c['path'])):
    selected.setdefault(c['group'],c)
if selected: save('recheck.csv',list(selected.values()))
print('status',Counter((r['source'],r['status']) for r in ledger))
print('recheck',Counter(c['target'] for c in selected.values()))
print('reviewed conflicts',[(x['reviewed_case'],x['links_reserved'],x['links_val'],x['prior_pilot']) for x in ledger if x['status']=='reviewed train' and (x['links_reserved'] or x['links_val'] or x['prior_pilot']=='validation')])
print('fresh flags',Counter((r['linked_groups']>0,inv[r['path']]['folder']) for r in ledger if r['path'] in fresh))
print('targets',Counter((r['role'],r['target']) for r in typed))
