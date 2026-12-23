from sheets import *
from collections import defaultdict
from itertools import combinations
# Rebuild hard groups independently of perceptual-hash links.
edges=defaultdict(set)
def join(a,b):
 edges[a].add(b);edges[b].add(a)
def merge(rows,key):
 first={}
 for r in rows:
    k=r[key]
    if k:join(r['group'],first.setdefault(k,r['group']))
merge(I,'pixel_hash')
merge(g.alloc,'unit')
merge(g.read('reconciliation/scene_groups.csv'),'cluster')
merge(g.read('recovery/candidates.csv'),'unit')
for r in g.read('calibration_821d/human_pairs.csv'):
 if r['truth']=='same':join(g.key[r['a']],g.key[r['b']])
for e in g.read('split_821/inspect.csv'):
 im={t['case']:t['group'] for t in g.alloc+g.read('split_821/queue.csv')}
 if e['a'] in im and e['b'] in im:join(im[e['a']],im[e['b']])
graph={}
for r in I:
 k=r['group']
 if k in graph:continue
 todo=[k];c={k}
 while todo:
    new=edges[todo.pop()]-c;c.update(new);todo.extend(new)
 for x in c:graph[x]=c
pilot={r['group'] for r in I if r['prior_pilot']=='validation'}
reserve=g.blocked|val|pilot|{r['group'] for r in g.alloc if r['role']=='diagnostic_only'}
hard={x for k in reserve for x in graph.get(k,{k})}
sim=defaultdict(set)
for e in g.read('scale_820/similarity.csv'):
 x,y=e['left'],e['right']
 sim[x].add(y);sim[y].add(x)
direct={k for k,c in graph.items() if any(sim[x]&hard for x in c)}
if __name__=='__main__':
 for r in pool:
    k=r['group']
    if k in hard|direct:print(r['case'],('linked' if k in hard else 'direct'),len(graph[k]&pilot),len(graph[k]&val),len(graph[k]&g.blocked))
 for src in ['Islam','Pathirana']:
    b=[r for r in I if r['group'] not in hard|direct and r['source']==src]
    print(src,len(b),Counter(r['source_labels'] for r in b),Counter(r['source_labels'] for r in b if r['group'] not in known))
    print('prior',Counter((r['prior_hold'].split(' |')[0],r['status']) for r in b if r['group'] not in known and (r['mapped_hints'] or src=='Pathirana')).most_common(20))
