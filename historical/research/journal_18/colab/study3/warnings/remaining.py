from follow import *
if __name__=='__main__':
    todo=[]
    for g in extra:
        for h in sorted({r['group'] for r in guards.values() if r['source']=='Islam'}):
            a,b=pick(g),pick(h)
            todo.append(dict(case=a,guard=b,left=ids[g],right=ids.get(h,b)))
    with ThreadPoolExecutor(4) as pool:
        keys=sorted({r[k] for r in todo for k in ('case','guard')})
        geo.cache=dict(zip(keys,pool.map(geo.load,keys)))
        results=list(pool.map(geo.compare,todo))
    save('remaining_geometry.csv',results)
    print(len(results),[(r['left'],r['right'],r['inliers']) for r in results if r['inliers']>=6 or r['corr']>=.9])
