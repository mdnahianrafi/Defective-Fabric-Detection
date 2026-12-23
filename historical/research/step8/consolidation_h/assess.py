"""Step 8.6H. Read-only assessment of prior evidence. No training exports."""
import csv,json,hashlib
from collections import Counter
from pathlib import Path
from itertools import combinations
from PIL import Image
import sys
D=Path(__file__).resolve().parent
S=D.parent
R=S.parent
sys.path.insert(0,str(S))
from similarity import orientations

def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,data):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

if not __debug__:
    raise RuntimeError('Enable assertions')
M=R/'methodology/multiclass_v1'
protocol=read(M/'protocol.json')
lock=R/'step7/evaluation_lock/manifest_v2.json'
assert sha(lock)==protocol['reference_sha256']
ref=read(lock)
e=ref['fit_and_tuning_exclusions']
base=R.parent/ref['source_roots']['local_dataset']
inv={x['path']:x for x in rows(R/'step2/provisional_groups.csv')}
reserved={inv[p]['pixel_sha256'] for p in e['local_paths'] if p in inv}
protected=set(e['groups'])|{x['provisional_family'] for x in rows(R/'step7/islam_pair_feasibility/candidate_pairs.csv')}
for p in ['expanded/auxiliary_holds.json','initial_positive_only/similarity_holds.json']:
    protected.update(read(S/p))
opt=rows(S/'reconciliation_c/updated_options.csv')
assert len(opt)==107 and len(ref['items'])==128
assert Counter(x['label'] for x in ref['items'])==ref['counts']
assert len({x['group'] for x in opt})==len({inv[x['path']]['pixel_sha256'] for x in opt})==107
for x in opt:
    p=x['path']
    assert x['authorized_for_fit']=='no' and x['group'] not in protected
    assert p not in e['local_paths'] and inv[p]['pixel_sha256'] not in reserved
    assert sha(base/p)==inv[p]['sha256'] and inv[p]['sha256'] not in e['exact_image_sha256']
g=read(S/'review_g/sensitivity.json')
assert sha(S/'review_g/step_8_6g_review.json')==g['review_sha256']
assert g['before']['units']==g['after']['units']
islam={x['case']:x for x in opt if x['case'][0] in 'TV'}
assert set(islam)==set(sum(g['after']['units'],[]))|set(g['after']['flagged'])
matrix=[]
for label in sorted({x['label'] for x in opt}):
    entries=[x for x in opt if x['label']==label]
    counts=Counter(x['role'] for x in entries)
    clean=[x for x in entries if x['case'] not in g['after']['flagged']]
    post=Counter(x['role'] for x in clean)
    matrix.append(dict(label=label,total=len(entries),draft_train=counts['train'],draft_validation=counts['validation'],
                       unassigned=counts['unassigned'],screened_train=post['train'],screened_validation=post['validation'],
                       screened_groups=g['after']['groups'].get(label,'not assessed by G')))
write('support.csv',matrix)
reviews={a['id']:a for p in ['recovery/step_8_6b_review.json','reconciliation_c/step_8_6c_review.json'] for a in read(S/p)['answers']}
early=read(S/'reconciliation/evidence.json')['review']
probes=[]
views={}
for x in opt:
    k=x['case']
    if k in islam:
        continue
    p=x['path']
    with Image.open(base/p) as im:
        w,h=im.size
    if k.startswith('R'):
        t=early[k[1:]]
        assert t['group']==x['group'] and t['path']==p and t['ambiguous']=='no'
        assert all(b[0]=='stain_candidate' for b in t['human'])
        boxes=[b[1:] for b in t['human']]
        if not boxes:
            assert t['verdict']=='no_visible_defect'
    else:
        t=reviews[k]
        assert t['sha256']==inv[p]['sha256'] and (w,h)==(t['width'],t['height'])
        assert all(b['type']=='Stain' for b in t['boxes'])
        boxes=[b['xyxy'] for b in t['boxes']]
        assert t['decision']==('Visible defects' if boxes else 'No visible defect')
    assert bool(boxes)==(x['label']=='stain_candidate')
    scale=640/max(w,h)
    sizes=[]
    for l,u,r,b in boxes:
        assert 0<=l<r<=w and 0<=u<b<=h
        sizes.append(min(r-l,b-u)*scale)
    probes.append(dict(case=k,boxes=len(boxes),shortest_side_at_640=round(min(sizes),2) if sizes else '',under_10px=sum(z<10 for z in sizes)))
    views[k]=orientations(base/p)
write('stain_geometry.csv',probes)
matches=[]
def compare(a,b,y):
    dist=min((u^v).bit_count() for u in views[a] for v in y)
    if dist<=12:
        matches.append(dict(case=a,other=b,distance=dist))
for a,b in combinations(views,2):
    compare(a,b,views[b])
ph={x['path']:int(x['phash'],16) for x in map(json.loads,(R/'step2/image_features.jsonl').read_text().splitlines())}
refs={t['path']:t['id'] for t in ref['items'] if t['cohort']=='Pathirana'}
barred=sorted(p for p in e['local_paths'] if inv[p]['folder'] in ('stain','defect_free'))
assert set(refs)<=set(barred)
for i,p in enumerate(barred):
    for a in views:
        compare(a,refs.get(p,f'protected_{i}'),[ph[p]])
flagged={x[k] for x in matches for k in ('case','other') if x[k] in views}
retained=[x for x in opt if x['case'] in views and x['case'] not in flagged]
print(len(barred),Counter((x['label'],x['role']) for x in retained))
seed=protocol['development']['candidate_seeds'][0]
trial=[]
for label in ('stain_candidate','reviewed_negative'):
    pool=[x for x in retained if x['label']==label]
    count=round(len(pool)/5)-sum(x['role']=='validation' for x in pool)
    free=sorted((x for x in pool if x['role']=='unassigned'),
                key=lambda x:hashlib.sha256(f"{seed}/{x['group']}".encode()).digest())
    assert 0<=count<=len(free)
    for x in pool:
        role=x['role']
        if role=='unassigned':
            role='validation' if x in free[:count] else 'train'
        trial.append(dict(case=x['case'],group=x['group'],label=label,prior=x['role'],
                          scenario=role,authorized_for_fit='no'))
assert len(trial)==len({x['group'] for x in trial})==len(retained)
write('stain_scenario.csv',trial)
result=dict(reference_counts=ref['counts'],button_families=len({x['scoring_family'] for x in ref['items'] if x['label']=='broken_button'}),
   pathirana_cases=len(views),protected_hashes=len(barred),set_aside=sorted(flagged),
   remaining=Counter(x['label'] for x in retained),remaining_boxes=sum(x['boxes'] for x in probes if x['case'] not in flagged),
   stain_boxes=sum(x['boxes'] for x in probes),under_10px=sum(x['under_10px'] for x in probes),
   minimum_projected_side=min(x['shortest_side_at_640'] for x in probes if x['boxes']),similarity_flags=matches,training_authorized=False)
(D/'checks.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print({k:v for k,v in result.items() if k!='similarity_flags'},len(matches),matches[:5])
