"""Feasibility only. Case IDs are development evidence, never a training loader."""
import csv,sys,re
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'reconciliation'))
from neighbors import key
from prepare import rows

if not __debug__:
    raise RuntimeError("Enable checks")
C=D.parent/'reconciliation'
active={x['case']:x for x in rows(D.parent/'reconciliation_c/updated_options.csv') if x['case'][0] in 'TV'}
reps={x['id']:x for x in rows(C/'representatives.csv')}
pairs=rows(D/'pairs.csv')
assert len(active)==63 and len(pairs)==1953 and {(x['a'],x['b']) for x in pairs}==set(combinations(sorted(active),2))
assert all(reps[k]['group']==x['group'] for k,x in active.items())
classes=sorted({x['label'] for x in active.values()})
def save(name,data):
    with (D/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

def stamp(p):
    # Nonstandard timestamps supply watch flags only, never ground truth.
    s=Path(p).name.split('.rf.')[0]
    if s.startswith('IMG_2024'):
        digits=re.sub('[^0-9]','',s)
        if len(digits)==14:
            return key(digits[:8]+'_'+digits[8:])
    return key(p)

known={x['group']:k for k,x in reps.items()}
extra=set()
for x in rows(D.parents[1]/'step5/islam_matches.csv'):
    g=x['screened_group']
    if g not in known:
        known[g]='X'+str(len(extra)+1).zfill(3)
        extra.add(known[g])
        reps[known[g]]=dict(group=g,path=x['path'])
save('extra_groups.csv',[dict(case=k,group=reps[k]['group']) for k in sorted(extra)])
clocks={k:stamp(x['path']) for k,x in reps.items()}
edges=[]
for a,b in combinations(sorted(reps),2):
    u,v=clocks[a],clocks[b]
    if u and v and u[0]==v[0]:
        gap=abs(u[1]-v[1])
        if u[0]=='time':
            gap=int(gap.total_seconds())
        if gap<=(30 if u[0]=='time' else 2):
            edges.append(dict(a=a,b=b,kind=u[0],gap=gap))
save('capture_flags.csv',edges)
prior=rows(D.parent/'recovery/units.csv')
def group(mode):
    parent={k:k for k in reps}
    def find(k):
        while parent[k]!=k:
            k=parent[k]
        return k
    def join(a,b):
        i,j=sorted((find(a),find(b)))
        parent[j]=i
    for x in prior:
        for k in x['members'].split():
            join(x['unit'],k)
    for x in pairs:
        if int(x['points'])>=8 or (mode=='full' and int(x['phash_distance'])<=12):
            join(x['a'],x['b'])
    for x in edges:
        if mode!='full' and (x['a'] in extra or x['b'] in extra):
            continue
        if mode!='direct' or (x['a'] in active and x['b'] in active):
            join(x['a'],x['b'])
    veto={find(k) for k in reps if k.startswith(('H','X'))}
    veto.update(find(x['unit']) for x in prior if x['reason']=='scene review')
    members=defaultdict(list)
    for k in sorted(active):
        members[find(k)].append(k)
    return members,veto

if __name__=='__main__':
    data=[]
    for mode in ('direct','bridges','full'):
        members,veto=group(mode)
        for g,ks in members.items():
            data.append(dict(mode=mode,unit=g,cases=' '.join(ks),hold=int(g in veto),**Counter(active[k]['label'] for k in ks)))
        print(mode,len(members),'flagged',sum(len(v) for g,v in members.items() if g in veto))
        for c in classes:
            sizes=[sum(active[k]['label']==c for k in ks) for g,ks in members.items() if g not in veto]
            print(c,sum(sizes),sum(t>0 for t in sizes),max(sizes,default=0))
    save('components.csv',[{**dict.fromkeys(classes,0),**x} for x in data])

