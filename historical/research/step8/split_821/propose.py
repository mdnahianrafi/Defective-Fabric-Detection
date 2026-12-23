from screen import *
from collections import Counter,defaultdict
from itertools import combinations

evidence={r['case']:r for r in rows(A/'reviewed.csv')}
extra={r['id']:r for r in rows(A/'review_audit.csv')}
old=defaultdict(set)
for r in inv.values():
    if r['prior_pilot']:old[r['group']].add(r['prior_pilot'])
meta={r['case']:r for r in rows(D/'images.csv')}
assert len(meta)==324
pairs=rows(D/'pairs.csv')
assert len(pairs)==324*323//2
flags=[r for r in pairs if int(r['inliers'])>=6]
flagged={e[k] for e in flags for k in ('a','b')}
if flags:save('inspect.csv',flags)
data=[]
tasks=[]
for k,r in cases.items():
    m=meta[k]
    assert m['sha256']==r['sha256']
    stem=dict(case=k,source=r['source'],path=r['path'],sha256=r['sha256'],group=r['group'],width=m['width'],height=m['height'])
    if k.startswith('W'):
        assert r['linked_groups']=='0' and r['status']=='needs whole-photo review'
        tasks.append(dict(**stem,status='inspect scene' if k in flagged else 'unlabeled',batch=queue[int(k[1:])-1]['batch']))
        continue
    if k in evidence:
        a=evidence[k]
        role='train' if a['role']=='train' else ('validation_817' if k.startswith('P') else 'validation_816')
        target=a['target']
        boxes=json.loads(a['xyxy'])
        unit=a['unit']
        why='previous development role'
    else:
        a=extra[k]
        target=a['reviewed']
        boxes=[b['xyxy'] for b in json.loads(a['boxes'])]
        unit=r['group']
        linked=set(a['withhold_groups'].split('|'))-{''}
        pile=set().union(*(old[g] for g in linked))
        assert not linked.intersection(t['group'] for t in cases.values())
        role='hold'
        why=a['status']
        if why.startswith('prior pilot link'):
            assert len(pile)==1
            role='train' if pile=={'shared'} else 'diagnostic_only'
            why='pilot '+next(iter(pile))+' link, omit all neighboring groups'
    assert a['sha256']==r['sha256']
    assert (target=='no visible target')==(not boxes)
    for x,y,X,Y in boxes:
        assert 0<=x<X<=int(m['width']) and 0<=y<Y<=int(m['height'])
    data.append(dict(**stem,unit=unit,target=target,xyxy=json.dumps(boxes),role=role,reason=why))
byid={r['case']:r for r in data}
for e in flags:
    a,b=[byid.get(e[k]) for k in ('a','b')]
    if not a or not b or a['role']==b['role'] or 'hold' in (a['role'],b['role']): continue
    for r in (a,b):
        if r['case'] in extra:
            r.update(role='hold',reason='cross-role geometric flag')
for col in ['unit','group','sha256']:
    assigned=defaultdict(set)
    for r in data:assigned[r[col]].add(r['role'])
    assert all(len(v)==1 for v in assigned.values())
save('proposal.csv',data)
save('queue.csv',tasks)
print(Counter((r['role'],r['target']) for r in data))
print(Counter(t['status'] for t in tasks))
print('flags',len(flags),[e for e in flags if e['a'] in byid and e['b'] in byid][:15])
