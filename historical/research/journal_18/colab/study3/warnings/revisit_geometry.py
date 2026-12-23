from revisit import *
from concurrent.futures import ThreadPoolExecutor
import geometry as geo
candidates='T062 T066 U088 U089 U091 U125 U009 T123 T044 U086'.split()
todo=[]
for code in candidates:
    own=[r['case'] for r in cases_in_review.values() if r['code']==code]
    aliases={data[k]['group'] for k in manual[code]}
    aliases.update(data[x['guard']]['group'] for x in records[code] if int(x['inliers'])>=4 or float(x['corr'])>=.85)
    aliases.update(h for h in G[index[code]] if h in bad)
    for g in sorted(aliases):
        for a,b in product(own,groups[g]):
            todo.append(dict(case=a,guard=b,code=code,right=ids.get(g,b)))
with ThreadPoolExecutor(4) as pool:
    keys=sorted({r[k] for r in todo for k in ('case','guard')})
    geo.cache=dict(zip(keys,pool.map(geo.load,keys)))
    results=list(pool.map(geo.compare,todo))
save('revisit_geometry.csv',results)
for code in candidates:
    rr=[r for r in results if r['code']==code]
    top=max(rr,key=lambda r:(r['inliers'],r['corr']))
    print(code,len(rr),top['inliers'],top['right'],max(r['corr'] for r in rr))

