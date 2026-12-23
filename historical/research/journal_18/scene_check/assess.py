"""Keep original flags, create only proposed training-side queues."""
from links import *

if not __debug__: raise RuntimeError('Run with assertions enabled')
assert json.loads((J/'design.json').read_bytes())['training_enabled'] is False
runs=read(J/'runs.csv')
assert len(runs)==18 and all(r['status']=='BLOCKED' for r in runs)
geometry=read(OUT/'geometry.csv')
distance={r['group']:int(r['distance']) for r in read(OUT/'held_distance.csv')}
assert set(distance)==query and min(distance.values())>12
assert len(geometry)==len({(r['a'],r['b']) for r in geometry})==len(query)*(len(P-bad)-1)
assert all(r['a'] in query and r['b'] in P-bad and r['a']!=r['b'] for r in geometry)
validation={r['group'] for r in dec.values() if r['prior_role']=='evaluation only'}
assert not validation&query
H=G.subgraph(P)
routes=nx.multi_source_dijkstra_path(G,sorted(bad&set(G)),weight=None)
local=nx.multi_source_dijkstra_path(H,sorted(P&(bad|validation)),weight=None)
assert all(len(routes[g])>=3 for g in group.values())
strong=nx.Graph()
strong.add_nodes_from(query)
for r in geometry:
    if int(r['inliers'])>=6:strong.add_edge(r['a'],r['b'])
for field in ['unit','possible_family']:
    seen={}
    for r in status:
        if r['source']=='Pathirana' and r[field]:
            g=dec[r['case']]['group']
            strong.add_edge(g,seen.setdefault(r[field],g))
warnings={dec[r['case']]['group'] for r in status if r['status']=='geometry check'}
hold=set(local)|validation|warnings
links=[]
for t in [0,6,8,10,12]:
    net=nx.Graph()
    net.add_nodes_from(G)
    net.add_edges_from((a,b) for a,b,d in G.edges(data=True) if d['weight']<=t)
    for mode,graph in [('all',net),('Pathirana',net.subgraph(P))]:
        reached=nx.multi_source_dijkstra_path(graph,sorted(bad&set(graph)),weight=None)
        links.append(dict(limit=t,scope=mode,connected=len(set(group.values())&reached.keys())))
write('sensitivity.csv',links)
write('feature_links.csv',[r for r in geometry if int(r['inliers'])>=6])
reviews={x['id']:x for x in json.loads((D/'Pathirana_review.json').read_bytes())['answers']}
assert hashlib.sha256((D/'Pathirana_review.json').read_bytes()).hexdigest()==DIGESTS['Pathirana']
trace=[]
new=[]
for r in status:
    k=r['case']
    g=dec[k]['group']
    if g not in query:continue
    family=nx.node_connected_component(strong,g)
    assert r['sha256']==reviews[k]['sha256'] and reviews[k]['decision']=='Visible defects'
    if g in warnings: reason='thin box'
    elif family&validation: reason='geometry link to prior validation' if g not in validation else 'validation'
    elif g in local:reason='same-source route'
    elif family&hold:reason='related view'
    else:reason='proposed shared training'
    if reason=='proposed shared training':
        assert family<=P-bad-validation and not family&hold
        new.append(r)
    path=list(reversed(routes.get(g,[])))
    route=list(reversed(local.get(g,[])))
    trace.append(dict(case=k,photo=names[g],sha256=r['sha256'],original_warning=r['indirect'],
        reason=reason,boxes=len(reviews[k]['boxes']),nearest_held_distance=distance[g],
        linked_views=' | '.join(sorted(bygroup[v]['path'] for v in family if v!=g)),
        same_source_path=' -> '.join(bygroup[v]['path'] for v in route),
        shortest_groups=' -> '.join(path),sources=' -> '.join(src[v] for v in path),
        distances=' '.join(str(G[a][b]['weight']) for a,b in zip(path,path[1:])),approved=0))
write('trace.csv',trace)
previous=read(D/'first_candidates.csv')
original=read(J/'candidate_review.csv')
all_rows=previous+new
assert len({x['sha256'] for x in all_rows+original})==len(original)+len(all_rows)
assert not excluded & {x['sha256'] for x in all_rows}
pixels={r['sha256']:r['pixel_sha256'] for r in read(R/'step2/provisional_groups.csv')}
add_pixels={pixels[x['sha256']] for x in all_rows}
assert len(add_pixels)==len(all_rows)
assert add_pixels.isdisjoint({pixels[h] for h in excluded if h in pixels}|{pixels[x['sha256']] for x in original})
assert not {dec[x['case']]['group'] for x in all_rows}&(bad|validation)
assert len(trace)==43 and sum(x['original_warning']=='1' for x in trace)==40
assert len(new)==30 and len(previous)==30
assert not {x['unit'] for x in all_rows}&{x['unit'] for x in read(J/'dispute_hold.csv')}
assert len(read(A/'disputed_only.csv'))==30 and len(read(A/'related_hold.csv'))==122
queue=[]
for x in all_rows:
    g=dec[x['case']]['group']
    family=nx.node_connected_component(strong,g) if g in query else {g}
    companions=[p['case'] for p in original if by_path[p['path']] in family or p['unit']==x['unit']]
    queue.append(dict(case=x['case'],source=x['source'],path=x['path'],sha256=x['sha256'],
        stage='earlier' if x in previous else 'scene screen',unit=x['unit'],family=min(family) if g in query else x['unit'],
        previous_partners=' '.join(companions),prior_role=x['prior_role'],archive_split=x['archive_split'],
        original_indirect=x['indirect'],approved=0))
write('proposed_additions.csv',queue)
print(Counter((r['original_warning'],r['reason']) for r in trace))
print('hold',[(r['photo'],r['reason']) for r in trace if r['reason']!='proposed shared training'])
print('new',len(new),'boxes',sum(len(reviews[r['case']]['boxes']) for r in new),'total',len(original)+len(queue))
print('companions',[(x['case'],x['previous_partners']) for x in queue if x['previous_partners']])
print('hops',Counter(len(routes[g])-1 for g in group.values()))

