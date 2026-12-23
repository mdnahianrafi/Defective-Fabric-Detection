import csv,collections
def read(p):return list(csv.DictReader(open(p+'.csv')))
groups={r['group']:r for r in read('groups')}
adj=collections.defaultdict(set)
for e in read('../scale_820/similarity'):
 for x,y in [('left','right'),('right','left')]:adj[e[x]].add(e[y])
out=[]
for r in read('blind_key'):
 hits=collections.Counter(groups.get(g,{}).get('route','other source') for g in adj[r['group']])
 out.append(dict(id=r['case'],group=r['group'],reserved=hits['protected']+hits['paired reserve'],links=sum(hits.values()),status='hold'))
print(len(out),sum(bool(r['reserved']) for r in out),[r for r in out if not r['reserved']])
with open('family_audit.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]))
 w.writeheader()
 w.writerows(out)
print(collections.Counter(r['route'] for r in groups.values() if r['hint']=='Broken_button'))
print(len({r['sha256'] for r in read('files')}))
