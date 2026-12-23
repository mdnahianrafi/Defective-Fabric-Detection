"""Step 8.21B. Audit metadata on protected groups and screen development representatives."""
import csv,hashlib,json,zipfile,sys,runpy,re
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
S=D.parent
R=S.parent
sys.path[:0]=[str(S),str(S/'split_821')]
from screen import inv,base,rows,ref
from similarity import orientations
def save(name,items):
    with (D/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(path):return json.loads(path.read_bytes())
assert __debug__
release=S/'split_821/release_1'
assert sha((release/'allocation.json').read_bytes())==load(release/'checksums.json')['allocation.json']
allocated={r['group']:r['role'] for r in load(release/'allocation.json')}
raw=R/'step1/raw/islam'
members={r['member']:r for r in rows(R/'step5/islam_matches.csv')}
labels=defaultdict(set)
split={}
with zipfile.ZipFile(raw/load(raw/'source_metadata.json')['filename']) as z:
    for part in ['train','valid','test']:
        d=json.loads(z.read(part+'/_annotations.coco.json'))
        cats={c['id']:c['name'] for c in d['categories']}
        files={}
        for r in d['images']:
            match=members[part+'/'+r['file_name']]
            p=match['path']
            assert inv[p]['sha256']==match['sha256'] and inv[p]['group']==match['screened_group']
            files[r['id']]=p
            split[p]=part
        for b in d['annotations']:labels[files[b['image_id']]].add(cats[b['category_id']])
assert len(split)==2468
pilot={}
with zipfile.ZipFile(S/'expanded/islam_multiclass_pilot.zip') as z:
    for n in z.namelist():
        if n.startswith('images/') and n.endswith('.jpg'):
            assert sha(z.read(n))==Path(n).stem
            pilot[Path(n).stem]=n.split('/')[1]
assert Counter(pilot.values())=={'train':215,'val':54}
family=runpy.run_path(str(R/'step2/group_images.py'))['islam_family']
bygroup=defaultdict(list)
ledger=[]
for p in sorted(split):
    i=inv[p]
    g=i['group']
    bygroup[g].append(p)
    ledger.append(dict(path=p,group=g,family=family(p),sha256=i['sha256'],source_partition=split[p],
        marked_augmentation=int('augmented' in p.lower()),source_labels='|'.join(sorted(labels[p])),
        prior_role=i['status'],pilot_file=pilot.get(i['sha256'],''),pilot_group=i['prior_pilot'],release_group=allocated.get(g,'')))
assert len(bygroup)==707 and sum(bool(x['pilot_file']) for x in ledger)==269
save('files.csv',ledger)
print(len(set(x['family'] for x in ledger)),sum(x['marked_augmentation'] for x in ledger))
features={r['path']:int(r['phash'],16) for r in map(json.loads,(R/'step2/image_features.jsonl').read_text().splitlines())}
paths=list(features)
hashes=np.array(list(features.values()),dtype=np.uint64)
groups=[]
links=[]
for g,ps in sorted(bygroup.items()):
    i=inv[ps[0]]
    role=i['status']
    reserved=role in ('protected','paired reserve')
    assert all((inv[p]['status'] in ('protected','paired reserve'))==reserved for p in ps)
    pool=[p for p in ps if 'augmented' not in p.lower()]
    rep=min(pool or ps,key=lambda p:(int(inv[p]['boundary_flags']),p))
    hints=sorted(set.union(*(labels[p] for p in ps)))
    route=role if reserved else allocated.get(g) or i['prior_pilot'] or 'unused'
    if route=='unused' and not pool:route='marked only'
    if route=='unused':
        assert sha((base/rep).read_bytes())==inv[rep]['sha256']
        v=np.array(orientations(base/rep),dtype=np.uint64)
        assert v[0]==features[rep]
        dist=np.bitwise_count(v[:,None]^hashes).min(axis=0)
        flags=set()
        for j in np.flatnonzero(dist<=12):
            other=inv[paths[j]]
            h=other['group']
            if h==g:continue
            reason=other['status'] if other['status'] in ('protected','paired reserve') else allocated.get(h) or other['prior_pilot'] or 'other'
            flags.add(reason)
            links.append(dict(group=g,other=h,role=reason,distance=int(dist[j])))
        if flags-{'other'}:route='direct conflict'
        elif int(i['links_reserved']) or int(i['linked_groups']):route='variant or other link'
        else:route='check prior hold'
    groups.append(dict(group=g,hint='|'.join(hints),files=len(ps),unmarked=len(pool),route=route,representative=rep if not reserved else '',family_links=i['linked_groups']))
save('groups.csv',groups)
save('links.csv',links)
for k in ('Broken_button','Hole','Sewing_error','Button_hike','Color_defect'):
    print(k,Counter(r['route'] for r in groups if k in r['hint'].split('|')))
print(Counter(r['route'] for r in groups))
