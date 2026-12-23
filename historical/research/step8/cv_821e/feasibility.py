"""Feasibility only. Never fit or change archived roles."""
import csv,hashlib,json,zipfile,collections,itertools
from pathlib import Path
D=Path(__file__).resolve().parent
S=D.parent
strict=S/'recovery_821c/strict'
def read(p):return list(csv.DictReader((S/p).open(encoding='utf-8-sig')))
def save(name,items):
 with (D/name).open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(items[0]))
    w.writeheader()
    w.writerows(items)
def sha(b):return hashlib.sha256(b).hexdigest()
assert __debug__
for n,h in json.loads((strict/'checksums.json').read_bytes()).items():assert sha((strict/n).read_bytes())==h
alloc=json.loads((strict/'allocation.json').read_bytes())
a={r['case']:r for r in alloc}
assert a['Q02']['path']==next(r['path'] for r in read('recovery_d/triage.csv') if r['case']=='Sew3')
assert read('recovery_d/reviewer_decision.csv')[0]['a_visible_sewing_error']=='no'
assert a['Q02']['target']=='sewing_error'
pool=[r for r in alloc if r['role']=='train' and r['case']!='Q02']
assert len(pool)==212
with zipfile.ZipFile(strict/'four_class.zip') as z:
 for r in pool:assert sha(z.read('train/images/'+r['case']+'.jpg'))==r['sha256']
parent={}
def find(x):
 while x in parent:x=parent[x]
 return x
def join(x,y):
 u,v=sorted([find(x),find(y)])
 if u!=v:parent[v]=u
for e in read('scale_820/similarity.csv'):join(e['left'],e['right'])
for r in alloc:join(r['group'],'unit_'+r['unit'])
key={r['case']:r['group'] for r in read('review_g/key.csv')}
for r in read('calibration_821d/human_pairs.csv'):
 if r['truth']=='same':join(key[r['a']],key[r['b']])
for e in read('split_821/inspect.csv'):
 if e['a'] in a and e['b'] in a:join(a[e['a']]['group'],a[e['b']]['group'])
blocked={find(r['group']) for r in read('scale_820/inventory.csv') if r['status'] in ('protected','paired reserve')}
valid={find(r['group']) for r in alloc if r['role'] in ('valid','validation_816','validation_817')}
components=collections.defaultdict(list)
for r in pool:components[find(r['group'])].append(r)
assert not components.keys()&(blocked|valid)
print('components',len(components))
assert all(len({r['target'] for r in v})==1 for v in components.values())
targets=['hole','sewing_error','broken_button','no visible target','visible_stain']
summary=[]
for k in (2,3,5):
 bins=[[] for _ in range(k)]
 for label in targets:
    ids=[g for g,v in components.items() if v[0]['target']==label]
    ids.sort(key=lambda g:(-len(components[g]),sha(('20261213|'+g).encode())))
    counts=[0]*k
    for g in ids:
        j=min(range(k),key=lambda j:(counts[j],len(bins[j]),j))
        bins[j].extend(components[g])
        counts[j]+=len(components[g])
 records=[]
 for j,b in enumerate(bins,1):
    counts=collections.Counter(r['target'] for r in b)
    summary.append(dict(k=k,fold=j,train=len(pool)-len(b),held=len(b),**{label:counts[label] for label in targets}))
    for r in b:records.append(dict(held_fold=j,component=find(r['group']),**r))
 assert len(records)==len({r['case'] for r in records})==212
 for field in ['sha256','component','unit','group']:
    assert len({(r[field],r['held_fold']) for r in records})==len({r[field] for r in records})
 save(f'folds_{k}.csv',records)
save('counts.csv',summary)
print((D/'counts.csv').read_text())
evidence={r['case'] for r in read('review_815/reviewed_coverage.csv') if r['source']=='Islam' and r['disposition']=='development candidate'}
evidence.update(r['id'] for r in read('scale_820/review_audit.csv'))
assert evidence<=a.keys()
save('recovery.csv',[dict(case=i,target=a[i]['target'],role='conflict' if i=='Q02' else a[i]['role'],component_reserved=find(a[i]['group']) in blocked) for i in sorted(evidence)])
print(collections.Counter(('conflict' if i=='Q02' else a[i]['role']) for i in evidence))
