from review import *
import geometry as geo
from concurrent.futures import ThreadPoolExecutor
def number(k):
    m=re.search('IMG_(\\d{4,5})(?:_|$)',stem(data[k]))
    if m:return int(m[1][:4])
def clock(k):
    s=re.sub('[a-z]','',stem(data[k]))
    return timestamp({'path':s})
if __name__=='__main__':
    guard_groups={r['group'] for r in guards.values() if r['source']=='Islam'}
    requests=[]
    for g in left:
        if data[pick(g)]['source']!='Islam':continue
        for h in sorted(guard_groups):
            a,b=pick(g),pick(h)
            diff=abs(number(a)-number(b)) if number(a) and number(b) else 99999
            gap=abs(int((clock(a)-clock(b)).total_seconds())) if clock(a) and clock(b) else 99999
            if diff<=5 or gap<=60:
                todo=product(groups[g],groups[h])
            else:todo=[(a,b)]
            for i,j in todo:
                requests.append(dict(case=i,guard=j,left=ids[g],right=ids.get(h,b),sequence=diff,seconds=gap))
    with ThreadPoolExecutor(4) as pool:
        keys=sorted({r[k] for r in requests for k in ('case','guard')})
        geo.cache=dict(zip(keys,pool.map(geo.load,keys)))
        result=list(pool.map(geo.compare,requests))
    save('crosscheck.csv',result)
    print(len(result))
    print(sorted(set((r['left'],r['right']) for r in result if r['inliers']>=6 or r['corr']>=.90)))
