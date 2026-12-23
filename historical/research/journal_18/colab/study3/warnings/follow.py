"""Check adjacent captures among remaining Islam fitting records."""
from review import *
import geometry as geo
from crosscheck import number,clock
from concurrent.futures import ThreadPoolExecutor
other={r['case']:{**r,'path':byhash[r['sha256']]['path']} for r in audit if r['split']=='train' and r['source']=='Islam' and r['direct_warning']=='False'}
data.update(other)
cases.update(other)
for k,r in other.items():
    groups[r['group']].append(k)
extra=sorted({r['group'] for r in other.values()},key=key)
ids.update({g:f'U{n:03}' for n,g in enumerate(extra,1)})
if __name__=='__main__':
    gallery([(pick(g),ids[g]+' '+short(pick(g))) for g in extra],'adjacent',9)
    save('adjacent.csv',[dict(case=k,group=r['group'],code=ids[r['group']],stem=stem(r),target=r['target']) for k,r in other.items()])
    todo=[]
    for g in extra:
        for h in sorted({r['group'] for r in guards.values() if r['source']=='Islam'}):
            a,b=pick(g),pick(h)
            diff=abs(number(a)-number(b)) if number(a) and number(b) else 99999
            gap=abs(int((clock(a)-clock(b)).total_seconds())) if clock(a) and clock(b) else 99999
            if diff<=5 or gap<=60:
                for i,j in product(groups[g],groups[h]):
                    todo.append(dict(case=i,guard=j,left=ids[g],right=ids.get(h,b),sequence=diff,seconds=gap))
    with ThreadPoolExecutor(4) as pool:
        keys=sorted({r[k] for r in todo for k in ('case','guard')})
        geo.cache=dict(zip(keys,pool.map(geo.load,keys)))
        results=list(pool.map(geo.compare,todo))
    save('adjacent_geometry.csv',results)
    print(len(results),sorted(set((r['left'],r['right']) for r in results if r['inliers']>=6 or r['corr']>=.9)))
