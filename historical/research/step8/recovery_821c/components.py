import csv,collections,json
from pathlib import Path
D=Path(__file__).resolve().parent
S=D.parent
def read(p):return list(csv.DictReader((D/(p+'.csv')).open(encoding='utf-8-sig')))
def save(name,records):
 with (D/name).open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=records[0].keys())
    w.writeheader()
    w.writerows(records)
inventory=read('../scale_820/inventory')
inv={r['group']:r for r in inventory}
keys={r['group']:r['case'] for r in read('../islam_821b/blind_key')}
reserved={g for g,r in inv.items() if r['status'] in ('protected','paired reserve')}
links=collections.defaultdict(set)
edges=read('../scale_820/similarity')
for e in edges:
 x,y=e['left'],e['right']
 links[x].add(y)
 links[y].add(x)
allocation=json.loads((S/'split_821/release_1/allocation.json').read_bytes())
roles={r['group']:r['role'] for r in allocation}
units=collections.defaultdict(set)
for r in allocation:units[r['unit']].add(r['group'])
for unit in units.values():
 for g in unit:links[g].update(unit-{g})
def component(g,omit):
 visited={g}
 stack=[g]
 while stack:
    for h in links[stack.pop()]-visited-omit:
        visited.add(h)
        stack.append(h)
 return visited
hits=read('hits')
out=[]
for g,k in keys.items():
 a=[r for r in hits if r['case']==k]
 dev=component(g,reserved)
 boundary=set().union(*(links[h]&reserved for h in dev))
 out.append(dict(case=k,group=g,files_flagged=len(set(r['path'] for r in a)),pairs=len(a),
     minimum=min(int(r['distance']) for r in a),augmentation_only=int(all(r['aug']=='1' for r in a)),
     protected_count=len({r['target'] for r in a if r['role']=='protected'}),
     paired_count=len({r['target'] for r in a if r['role']=='paired reserve'}),
     dev_component=len(dev),component_id=min(dev),component_boundary=len(boundary),
     other_boundary=len(boundary-(links[g]&reserved)),status='hold'))
save('decisions.csv',out)
print(collections.Counter((r['minimum'],r['augmentation_only']) for r in out))
print(collections.Counter(r['dev_component'] for r in out))
print([r['case'] for r in out if not r['other_boundary']])
alerts=[]
for r in allocation:
 if r['role'] not in ('valid','train'):continue
 g=r['group']
 dev=component(g,reserved)
 boundary=set().union(*(links[h]&reserved for h in dev))
 if boundary or any(roles.get(h) in ('validation_816','validation_817','valid') for h in dev if r['role']=='train'):
    alerts.append(dict(case=r['case'],role=r['role'],unit=r['unit'],target=r['target'],dev_component=len(dev),boundary=len(boundary)))
print('release flags',len(alerts),collections.Counter(r['target'] for r in alerts))
if alerts:save('release_alerts.csv',alerts)

