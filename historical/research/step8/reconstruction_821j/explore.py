import sys,collections
sys.path.insert(0,'../eligibility_821g')
import audit as g
from collections import Counter
I=[r for r in g.inv if r['source'] in ['Islam','Pathirana']]
pool=g.read('cv_821h/folds_3.csv')
train={r['group'] for r in pool}
known={t['group'] for t in g.alloc+g.candidates}
val={t['group'] for t in g.alloc if t['role'].startswith('val')}|{g.candidates[2]['group']}
cache={}
for r in I:
 k=r['group']
 if k not in cache:
    c=g.component(k)
    for j in c:cache[j]=c
if __name__=='__main__':
 for src in ['Islam','Pathirana']:
    a=[r for r in I if r['source']==src and r['group'] not in g.blocked]
    print(src,len(a),Counter(r['source_labels'] for r in a))
    for name,b in [('strict',[r for r in a if not cache[r['group']]&(g.blocked|val)]),('direct',[r for r in a if not g.edges[r['group']]&(g.blocked|val) and r['group'] not in val])]:
        print(name,len(b),Counter(r['source_labels'] for r in b))
        print('unknown',Counter((r['status'],r['source_labels'],r['prior_pilot']) for r in b if r['group'] not in known).most_common(18))
        print('variants',Counter(r['source_labels'] for r in b if r['group'] in train))
 print(Counter(r['role'] for r in g.alloc))
