"""Reassessment of development candidates. Run with python -B. Never launches a detector."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib, io, json, csv, sys, zipfile, math
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
J=HERE.parent
R=J.parent
S=R/'step8'
BASE=R.parent/'Dataset Images/Dataset_for_Model'
sys.path[:0]=[str(S/'reconstruction_821j'),str(S/'eligibility_821g'),str(S)]
import binary as b
from similarity import orientations

if not __debug__ or json.loads((J/'design.json').read_text())['training_enabled']:
    raise RuntimeError('Requires assertions and a blocked development plan')

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def save(p,rows):
    with (HERE/p).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def index(p,k='sha256'):
    t=read(p)
    d={r[k]:r for r in t}
    assert len(d)==len(t)
    return d
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def sha(data):
    return hashlib.sha256(data).hexdigest()

outside=index(J/'outside_A.csv')
current=index(J/'candidate_review.csv')
excluded=index(J/'dispute_hold.csv')
held=index(S/'reconciliation_821m/fold_full_held.csv')
controls=index(S/'negatives_821l/liu_controls.csv')
disputes=index(S/'reconciliation_821m/sample_comparison.csv')
assert len(disputes)==30 and set(disputes)<=set(excluded) and len(excluded)==152
assert len(outside)==1776 and not set(outside)&(set(current)|set(excluded)|set(held))
assert len(controls)==199
inv={r['sha256']:r for r in b.I}
raw=R/'step1/raw/islam'
meta=json.loads((raw/'source_metadata.json').read_bytes())
archive=raw/meta['filename']
lock=R/'step7/evaluation_lock/manifest_v2.json'
assert digest(lock)==lock.with_suffix('.sha256').read_text().split()[0]
ref=json.loads(lock.read_bytes())
ex=ref['fit_and_tuning_exclusions']
protected={r['group'] for r in b.g.inv if r['status']=='protected'}|set(ex['groups'])
reserved={r['group'] for r in b.g.inv if r['status']=='paired reserve'}
assert not protected&reserved
pairdir=R/'step7/islam_pair_feasibility'
pairs=index(pairdir/'provisional_40_pairs.csv','provisional_family')
assert len(pairs)==40 and set(pairs)<=reserved
pilot={r['group'] for r in inv.values() if r['prior_pilot']=='validation'}
prev_eval={inv[h]['group'] for h in held}|b.val
dispute_groups={inv[h]['group'] for h in excluded}
base_groups={inv[h]['group'] for h in current if h in inv}
known_liu={r['sha256'] for r in read(S/'experiment_b_split/liu_native_review.csv')}
blocked_hash=set(ex['exact_image_sha256'])|set(controls)|set(excluded)|set(held)|set(current)|known_liu
blocked_pixels={r['pixel_sha256'] for r in read(R/'step2/provisional_groups.csv') if r['sha256'] in blocked_hash or r['group_id'] in protected}
first=index(S/'experiment_b_split/screened_split.csv')
draft=index(S/'experiment_b_split/pathirana_draft_boxes.csv')
earlier=index(R/'step3/custody_only/sample_key.csv','source_sha256')
prior=index(S/'reconstruction_821j/ledger.csv')
hole=index(S/'reconciliation/hole_screen.csv','group')
by_group=defaultdict(set)
for name,field in [('reconciliation/review_actions','proposed_action'),('reconciliation/priority_decisions','action'),
 ('scale_820/review_audit','reviewed'),('reconciliation_c/review_key','id'),('history_821f/reconciled','decision'),
 ('recovery/candidates','hold_reason'),('reconciliation/hole_screen','visual_screen')]:
    for r in read(S/(name+'.csv')):
        if r[field]: by_group[r['group']].add(name.split('/')[-1]+'='+r[field])
for r in b.g.alloc:
    by_group[r['group']].add('previous role='+r['role']+' '+r['target'])
for h,r in inv.items():
    if r['prior_hold'] not in ('','inactive definition'):
        by_group[r['group']].add(r['prior_hold'])
def pool(h):
    k=outside[h]
    r=inv[h]
    role=k['status']
    if r['source']=='Islam' and role=='prior decision or conflict':
        if r['invalid']=='0' and json.loads(r['archive_boxes']):
            if not int(r['links_reserved']):return '1_conflict'
            return '3_linked_conflict'
    if role=='paired reserve' and r['group'] in pairs:return '2_retained_pairs'
    if role=='pilot validation':return '3_pilot'
    if role=='group or exposure hold':return '3_exposure'
    if role=='evaluation only':return '3_evaluation'
    if role=='missing instance labels':return '4_pathirana'
    return 'carry_prior_hold'
focus={h:pool(h) for h in outside}
assert Counter(focus.values())=={'1_conflict':178,'2_retained_pairs':125,'3_pilot':117,'3_exposure':195,'3_evaluation':37,'3_linked_conflict':450,'4_pathirana':104,'carry_prior_hold':570}
wanted={h for h,p in focus.items() if p not in ('carry_prior_hold','3_evaluation')}
assert not wanted&blocked_hash
assert not {inv[h]['group'] for h in wanted}&(protected|dispute_groups)
def load_boxes():
    assert digest(archive)==meta['content_details']['sha256_hash']
    members=index(R/'step5/islam_matches.csv','member')
    boxes=defaultdict(list)
    with zipfile.ZipFile(archive) as z:
        for role in ('train','valid','test'):
            ann=json.loads(z.read(role+'/_annotations.coco.json'))
            cats={r['id']:r['name'].lower() for r in ann['categories']}
            names={}
            for row in ann['images']:
                m=members[role+'/'+row['file_name']]
                h=m['sha256']
                if h not in wanted: continue
                r=inv[h]
                assert r['archive_split']==role and m['path']==r['path']
                assert (row['width'],row['height'])==(int(r['width']),int(r['height']))
                names[row['id']]=h
            for a in ann['annotations']:
                if a['image_id'] not in names:continue
                h=names[a['image_id']]
                x,y,w,t=a['bbox']
                boxes[h].append([cats[a['category_id']],x,y,x+w,y+t])
    for h in wanted:
        if inv[h]['source']=='Islam' and focus[h]!='2_retained_pairs':
            assert boxes[h]==[[t.lower(),*coords] for t,*coords in json.loads(inv[h]['archive_boxes'])]
    return boxes

def check_files():
    features=[json.loads(l) for l in (R/'step2/image_features.jsonl').read_text().splitlines()]
    phash=np.array([int(r['phash'],16) for r in features],dtype=np.uint64)
    groups={r['path']:r['group'] for r in b.g.inv}
    signatures={r['path']:r for r in features}
    adj=defaultdict(set)
    for r in read(S/'scale_820/similarity.csv'):
        adj[r['left']].add(r['right'])
        adj[r['right']].add(r['left'])
    extra={}
    for h in sorted(wanted):
        r=inv[h]
        s=signatures[r['path']]
        assert r['path'] not in ex['local_paths'] and r['pixel_hash'] not in blocked_pixels
        assert s['sha256']==h and s['pixel_sha256']==r['pixel_hash']
        src=BASE/r['path']
        data=src.read_bytes()
        assert sha(data)==h
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            assert im.size==(int(r['width']),int(r['height']))
        if focus[h]=='2_retained_pairs':
            vals=np.array(orientations(src),dtype=np.uint64)
            assert vals[0]==int(s['phash'],16)
            dist=np.bitwise_count(vals[:,None]^phash).min(axis=0)
            for i in np.flatnonzero(dist<=12):
                g=groups[features[i]['path']]
                k=r['group']
                if k==g: continue
                adj[k].add(g)
                adj[g].add(k)
                link=tuple(sorted((g,k)))
                extra[link]=min(int(dist[i]),extra.get(link,99))
    save('pair_similarity.csv',[dict(left=a,right=c,distance=v) for (a,c),v in sorted(extra.items())])
    return adj
