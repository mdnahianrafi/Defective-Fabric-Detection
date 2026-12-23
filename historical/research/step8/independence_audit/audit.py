"""Metadata-only exposure audit. No training or inference."""
import csv, json, hashlib, zipfile, io
from collections import Counter, defaultdict
from pathlib import Path
D=Path(__file__).resolve().parent
S=D.parent
R=S.parent
F=Path('F:/fabricdetection')
V=F/'journal_source_repair_v2'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def sha(r): return r['sha256']
def index(rows): return {sha(r):r for r in rows}
files=read(R/'step2/provisional_groups.csv')
local=index(files)
assert len(local)==5921 and len(files)==5928
lock=R/'step7/evaluation_lock/manifest_v2.json'
assert hashlib.sha256(lock.read_bytes()).hexdigest()==lock.with_suffix('.sha256').read_text().split()[0]
m=json.loads(lock.read_bytes())
reserved=index(m['items'])
assert len(reserved)==128
v1={r['relative_path']:r for r in read(F/'journal_extension_v1/prepared/manifest.csv')}
v2=defaultdict(set)
runs=sorted((V/'colab results/campaign_v2_pilot/runs').glob('*_seed*'))
assert len(runs)==6
for role in ['control_train','repair_train','validation','pathirana_retrospective','aitex_fabric02_test']:
    rows=read(V/'pilot_candidate'/(role+'.csv'))
    if not role.endswith('train'):
        file='validation_predictions.csv' if role=='validation' else f'evaluation/{role}/predictions.csv'
        for run in runs:
            assert {r['image_id'] for r in rows}=={r['image_id'] for r in read(run/file)}
    for r in rows: v2[r['byte_sha256']].add('train' if role.endswith('train') else 'predicted')
b=S/'experiment_b_split'
with zipfile.ZipFile(b/'Fabric_Experiment_B.zip') as z:
    train,held=[index(csv.DictReader(io.StringIO(z.read('fold_full_'+k+'.csv').decode()))) for k in ('train','held')]
assert len(train)==1143 and len(held)==62 and not train.keys() & held.keys()
assert {r['case'] for r in held.values()}=={r['case'] for r in read(b/'A_B_cases.csv')}
a=index(read(S/'reconciliation_821m/fold_full_train.csv'))
assert a.keys() <= train.keys() and len(a)==1111
screen=index(read(b/'candidates.csv'))
liu={r['path']:r for r in read(S/'feasibility_821k/liu.csv')}
inv=index(read(S/'reconstruction_821j/inventory.csv'))
assert not reserved.keys() & (train.keys()|held.keys())
fitgroups={r['group'] for r in train.values()}
assert not fitgroups & set(m['locked_groups'])
near=set()
for r in read(S/'scale_820/similarity.csv'):
    for x,y in [('left','right'),('right','left')]:
        if r[x] in fitgroups: near.add(r[y])
features={r['sha256']:int(r['phash'],16) for r in map(json.loads,(R/'step2/image_features.jsonl').read_text().splitlines())}
def source(r):
    return {'fabric_defect':'Islam','stain':'Pathirana','defect_free':'Pathirana','Defect_images':'AITEX'}.get(r['folder'],'Liu')
output=[]
for r in files+[{'sha256':k} for k in sorted(reserved.keys()-local.keys())]:
    h=sha(r)
    if h not in local: r={}
    p=r.get('path')
    if p in v1: assert v1[p]['byte_sha256']==h
    t=reserved.get(h,{})
    src=source(r) if r else t['cohort']
    g=t.get('group',r.get('group_id'))
    l=liu.get(p,{})
    status=l.get('status',inv.get(h,{}).get('status',''))
    candidate=bool(l and status=='fresh unknown' and h not in screen and not any(int(l[k]) for k in ('near_reviewed','near_excluded','near_photo_plan')) and not any((features[h]^features[k]).bit_count()<=12 for k in screen))
    output.append(dict(source=src,path=r.get('path',t.get('path')),sha256=h,group_id=g,local=int(bool(r)),
        v1=v1[p]['split'] if p in v1 and v1[p]['included']=='1' else 'excluded' if p in v1 else '',
        v2='+'.join(sorted(v2.get(h,[]))),ab='train' if h in train else 'evaluated' if h in held else '',
        screen=screen.get(h,{}).get('id',''),earlier_status=status,liu_screen_survivor=int(candidate),
        reserved=t.get('label',''),scale_link_to_fit=int(g in near),family=t.get('scoring_family','')))
with (D/'exposure.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
for name,rows in [('local',[r for r in output if r['local']]),('reserved',[r for r in output if r['reserved']]),('controls',[r for r in output if r['earlier_status']=='reviewed']),('Liu screen',[r for r in output if r['liu_screen_survivor']]),('B panel',[r for r in output if r['screen']])]:
    print(name,len(rows),Counter((r['source'],r['v2']) for r in rows))
    if name=='reserved':print('flags',Counter(r['source'] for r in rows if r['scale_link_to_fit']))
    if name=='local':print('v1',Counter((r['source'],r['v1']) for r in rows));print('no role',Counter((r['source'],r['earlier_status']) for r in rows if not r['v2'] and r['v1'] in ('','excluded')))
print('Liu survivor textures',Counter(local[r['sha256']]['folder'] for r in output if r['liu_screen_survivor']))
staged=[r for r in read(V/'audit/aitex_inventory.csv') if r['class']=='clean' and r['name_format']=='canonical']
assert len(staged)==140
with (D/'staged.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['path','hash','fabric','reserved','v2'])
    for r in staged:
        h=r['byte_sha256']
        w.writerow([r['relative_path'],h,r['fabric_code'],int(h in reserved),'+'.join(sorted(v2.get(h,[])))])
print('staged',Counter(tuple(sorted(v2.get(r['byte_sha256'],[]))) for r in staged))
print('local distinct',Counter((source(r),tuple(sorted(v2.get(h,[])))) for h,r in local.items()))
print('no v2',[(r['path'],r['v1']) for r in output if not r['v2']])
print('ab',Counter((r['source'],r['ab']) for r in output if r['ab']))
print('locks',Counter((r['reserved'],r['v2']) for r in output if r['reserved']))
# Confirm counts against the saved package and the separate control list.
assert set(index(read(S/'negatives_821l/liu_controls.csv')))=={sha(r) for r in output if r['earlier_status']=='reviewed'}
assert not (set(train)|set(held)) & {sha(r) for r in output if r['earlier_status']=='reviewed'}
print('unused by A/B only',Counter(source(r) for h,r in local.items() if h not in train and h not in held))
print('lock links',Counter((r['reserved'],r['scale_link_to_fit']) for r in output if r['reserved']))
print('unique total',len(set(local)|{r['byte_sha256'] for r in staged}))
print('V2 unseen',[(r['relative_path'],r['audit_note']) for r in read(V/'audit/aitex_inventory.csv') if r['filename']=='0100_025_08.png'])
