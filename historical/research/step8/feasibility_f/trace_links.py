from collections import deque
from groups import active, edges, prior, pairs, extra, save, group
from collections import defaultdict

adj=defaultdict(dict)
def add(a,b,reason):
    if a!=b:
        adj[a][b]=adj[b][a]=reason
for x in prior:
    for k in x['members'].split():
        add(x['unit'],k,'prior component')
for x in pairs:
    if int(x['points'])>=8:
        add(x['a'],x['b'],x['points']+' inliers')
for x in edges:
    if x['a'] not in extra and x['b'] not in extra:
        add(x['a'],x['b'],x['kind']+' gap '+str(x['gap']))
members,veto=group('bridges')
stop={x['unit'] for x in prior if x['reason']=='scene review'}
out=[]
for g in sorted(veto & members.keys()):
    for k in members[g]:
        q=deque([([k],[])])
        seen={k}
        while q:
            path,why=q.popleft()
            a=path[-1]
            if a.startswith('H') or a in stop:
                out.append(dict(case=k,label=active[k]['label'],path=' -> '.join(path),reasons=' | '.join(why)))
                break
            for b in sorted(adj[a]):
                if b not in seen:
                    seen.add(b)
                    q.append((path+[b],why+[adj[a][b]]))
assert len(out)==sum(len(members[g]) for g in veto & members.keys())
save('review_paths.csv',out)
