from pathlib import Path
import csv,json,collections
D=Path(__file__).resolve().parent
S=D.parent
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
k={r['case']:r['group'] for r in read(S/'review_g/key.csv')}
x,=read(S/'recovery_d/reviewer_decision.csv')
k.update({x['case_a']:x['group_a'],x['case_b']:x['group_b']})
pairs=read(D/'human_pairs.csv')
edges=read(S/'scale_820/similarity.csv')
inv=read(S/'scale_820/inventory.csv')
reserve={r['group'] for r in inv if r['status'] in ('protected','paired reserve')}
groups={r['group'] for r in read(S/'islam_821b/blind_key.csv')}
def edge(a,b):return tuple(sorted([a,b]))
flags={edge(r['left'],r['right']) for r in edges}
same={edge(k[r['a']],k[r['b']]) for r in pairs if r['truth']=='same'}
different={edge(k[r['a']],k[r['b']]) for r in pairs if r['truth']=='different'}
assert not same&different
print('direct disagreements',flags&different)
result=[]
for root in ['split_821/release_1','recovery_821c/strict']:
 records=json.loads((S/root/'allocation.json').read_bytes())
 units=collections.defaultdict(set)
 for r in records:units[r['unit']].add(r['group'])
 roles={r['group']:r['role'] for r in records}
 for a,b in same:
    assert {roles.get(a),roles.get(b)}!={'train','valid'}
 for tag,links in [('screen',flags),('review_sensitivity',(flags-different)|same)]:
    graph=collections.defaultdict(set)
    for a,b in links:
        graph[a].add(b)
        graph[b].add(a)
    for u in units.values():
        for g in u:graph[g].update(u-{g})
    def reach(starts):
        seen=set(starts)
        stack=list(seen)
        while stack:
            for h in graph[stack.pop()]-seen:
                seen.add(h)
                stack.append(h)
        return seen
    blocked=reach(reserve)
    valid=reach({g for g,v in roles.items() if v=='valid'})
    train=[r for r in records if r['role']=='train']
    result.append(dict(version=root,rule=tag,review_groups_connected=len(groups&blocked),train_to_reserved=sum(r['group'] in blocked for r in train),train_to_valid=sum(r['group'] in valid for r in train)))
with (D/'impact.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=result[0])
 w.writeheader()
 w.writerows(result)
print(result)
