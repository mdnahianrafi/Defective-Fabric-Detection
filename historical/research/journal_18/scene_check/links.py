import sys
from pathlib import Path
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'review_results'))
from audit import *
import networkx as nx
dec={r['case']:r for r in read(A/'decisions.csv')}
comp, risk, bad, excluded=graph_guard(dec,read(A/'expanded_candidates.csv'))
inv=read(S/'scale_820/inventory.csv')
status=read(D/'candidate_status.csv')
rows=[r for r in status if r['indirect']=='1']
assert len(rows)==40
group={r['case']:dec[r['case']]['group'] for r in rows}
src={r['group']:r['source'] for r in inv}
names={r['group']:Path(r['path']).stem for r in inv if r['source']=='Pathirana'}
P=set(names)
edges=read(S/'scale_820/similarity.csv')+read(A/'pair_similarity.csv')
G=nx.Graph()
G.add_nodes_from(src)
by_path={r['path']:r['group'] for r in inv}
for x in list(dec.values())+read(J/'candidate_review.csv'):
    g=x.get('group') or by_path[x['path']]
    G.add_edge(g,x['unit'],weight=0)
for e in edges:
    a,b=e['left'],e['right']
    if not G.has_edge(a,b):G.add_edge(a,b,weight=int(e['distance']))

bygroup={r['group']:r for r in inv if r['source']=='Pathirana'}
assert len(bygroup)==sum(r['source']=='Pathirana' for r in inv)
query=set(group.values())|{dec[r['case']]['group'] for r in status if r['source']=='Pathirana' and r['review_queue']=='related view on hold'}
assert len(query)==43 and not query & bad
assert all(comp[g] in risk for g in group.values())
def write(name,items):
    with (OUT/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=items[0])
        w.writeheader()
        w.writerows(items)

