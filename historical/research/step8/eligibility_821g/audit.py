"""Audit development candidates without changing prior assignments."""
from pathlib import Path
import csv,json,hashlib
from collections import defaultdict
D=Path(__file__).resolve().parent
S=D.parent
F=S/'history_821f'
def read(p):
    with (S/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert __debug__
lock=S.parent/'step7/evaluation_lock/manifest_v2.json'
assert digest(lock)==json.loads((S.parent/'methodology/multiclass_v1/protocol.json').read_bytes())['reference_sha256']
ref=json.loads(lock.read_bytes())
ex=ref['fit_and_tuning_exclusions']
base=S.parent.parent/ref['source_roots']['local_dataset']
strict=S/'recovery_821c/strict'
for n,h in json.loads((strict/'checksums.json').read_bytes()).items():assert digest(strict/n)==h
alloc=json.loads((strict/'allocation.json').read_bytes())
a={r['case']:r for r in alloc}
inv=read('scale_820/inventory.csv')
edges=defaultdict(set)
def link(x,y):
    edges[x].add(y)
    edges[y].add(x)
for e in read('scale_820/similarity.csv'):link(e['left'],e['right'])
for r in alloc:link(r['group'],'unit_'+r['unit'])
key={r['case']:r['group'] for r in read('review_g/key.csv')}
for r in read('calibration_821d/human_pairs.csv'):
    if r['truth']=='same':link(key[r['a']],key[r['b']])
for e in read('split_821/inspect.csv'):
    if e['a'] in a and e['b'] in a:link(a[e['a']]['group'],a[e['b']]['group'])
def component(g):
    seen={g}
    todo=[g]
    while todo:
        new=edges[todo.pop()]-seen
        seen.update(new)
        todo.extend(new)
    return seen
blocked=set(ex['groups'])|{r['group'] for r in inv if r['status'] in ('protected','paired reserve') or r['sha256'] in ex['exact_image_sha256'] or r['path'] in ex['local_paths']}
pairs=read('history_821f/pairs.csv')
review={r['case']:r for r in read('history_821f/reconciled.csv')}
candidates=read('history_821f/key.csv')
active={k for k,v in a.items() if v['role'] in ('train','valid')}
ids=[r['case'] for r in candidates]
assert len(pairs)==1014 and {(p['a'],p['b']) for p in pairs}=={(k,j) for i,k in enumerate(ids) for j in active|set(ids[i+1:])}
for r in candidates:
    g=r['group']
    prefix=r['prior_hold'].split(' |')[0]
    if prefix.startswith('scene '):
        for t in inv:
            if t['prior_hold'].split(' |')[0]==prefix:link(g,t['group'])

def run():
    from PIL import Image
    historical=read('eligibility_821g/pairs.csv')
    prior={k for k,r in a.items() if r['role'].startswith('validation_')}
    assert {(p['a'],p['b']) for p in historical if p['b'] in prior}=={(k,j) for k in ids for j in prior}
    assert len(prior)==36
    plans={'F0117':('negative','hold'),'F0200':('sewing_error','train'),'F1001':('hole','development_check'),'F1017':('hole','hold')}
    output=[]
    for r in candidates:
        k=r['case']
        t=review[k]
        g=r['group']
        c=component(g)
        path=base/r['path']
        assert digest(path)==r['sha256']==t['sha256'] and t['group']==g
        assert all(v['sha256']!=r['sha256'] for v in alloc)
        with Image.open(path) as im:w,h=im.size
        boxes=json.loads(t['boxes'])
        target,role=plans[k]
        assert len(boxes)=={'F0117':0,'F0200':1,'F1001':1,'F1017':2}[k]
        for b in boxes:
            assert b['type'].lower().replace(' ','_')==target
            x,y,u,v=b['xyxy']
            assert 0<=x<u<=w and 0<=y<v<=h
        peak=max(int(p['inliers']) for p in pairs+historical if k in (p['a'],p['b']))
        assert peak<6
        linked=[v for v in alloc if v['group'] in c]
        if role=='hold':
            assert c&blocked
        else:
            assert c=={g} and not linked and not c&blocked
            assert r['path'] not in ex['local_paths'] and r['sha256'] not in ex['exact_image_sha256']
            if role=='development_check':assert not r['prior_pilot']
        output.append(dict(case=k,source=r['source'],path=r['path'],sha256=t['sha256'],group=g,width=w,height=h,target=target,xyxy=json.dumps([b['xyxy'] for b in boxes]),proposed_role=role,prior_pilot=r['prior_pilot'],protected_groups_reachable=len(c&blocked),max_inliers=peak))
    pool=read('cv_821e/folds_3.csv')
    assert len(pool)==212 and len({v['sha256'] for v in pool})==212
    assert len({r['group'] for r in output})==4
    with (D/'eligibility.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    print('PASS',[(r['case'],r['proposed_role'],r['max_inliers']) for r in output])
if __name__=='__main__':run()
