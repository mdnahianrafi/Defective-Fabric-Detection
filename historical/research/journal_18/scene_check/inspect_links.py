from links import *
sys.path.insert(0,str(A))
import sheets
sheets.P=OUT
groups=set(query)
for g in query:
    groups.update(nx.node_connected_component(G.subgraph(P),g)-bad)
if (OUT/'geometry.csv').exists():
    groups.update(r['b'] for r in read(OUT/'geometry.csv') if int(r['inliers'])>=6)
assert not groups&bad
items=[dict(case=('Q' if g in query else 'N')+names[g],path=bygroup[g]['path'],xyxy='[]',older_id=Path(bygroup[g]['path']).parent.name) for g in sorted(groups,key=lambda x:(int(names[x]),x))]
sheets.sheet('scenes',items,6,36,210,194)
write('scene_index.csv',sheets.out)
spot=[next(g for g in P if names[g]==str(s) and 'stain' in bygroup[g]['path']) for s in (9,228,99,195)]
assert not bad.intersection(spot)
sheets.sheet('spot',[dict(case=names[g],path=bygroup[g]['path'],xyxy='[]') for g in spot],2,4,360,320)
print(len(items))
