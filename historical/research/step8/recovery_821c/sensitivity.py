from components import *
for limit in [8,10,12]:
    links.clear()
    for e in edges:
        if int(e['distance'])<=limit:
            x,y=e['left'],e['right']
            links[x].add(y);links[y].add(x)
    for unit in units.values():
        for g in unit:links[g].update(unit-{g})
    def hits_reserved(g):return bool(component(g,set())&reserved)
    print(limit,sum(bool(links[g]&reserved) for g in keys),sum(hits_reserved(g) for g in keys),sum(hits_reserved(r['group']) for r in allocation if r['role']=='train'))
print(collections.Counter(x['distance'] for x in hits))
print(collections.Counter((bool(x['protected_count']),bool(x['paired_count'])) for x in out))

