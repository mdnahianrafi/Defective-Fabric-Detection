"""Follow up the seven plausible direct-screen survivors. No releases."""
from pathlib import Path
import sys, csv, json
from collections import defaultdict
D=Path(__file__).resolve().parent
R=D.parents[1]
C=D.parent/'reconciliation'
sys.path.insert(0,str(C))
from geometry import compare,features,cv,np
from neighbors import key
from prepare import rows,digest,annotations

def write(name,data):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

if not __debug__:
    raise RuntimeError('Enable checks')
base=R.parent/'Dataset Images/Dataset_for_Model'
holds=rows(D/'holds.csv')
reps={x['group']:x for x in rows(C/'representatives.csv')}
pilot={g:x for g,x in reps.items() if x['id'][0] in 'TV'}
links=defaultdict(set)
for x in rows(D/'links.csv'):
    links[x['group']].add(x['other'])
    links[x['other']].add(x['group'])
direct={x['group'] for x in holds if int(x['screened'])+int(x['excluded'])}
items=rows(R/'step5/islam_matches.csv')
by_path={x['path']:x for x in items}
labels=annotations()
def load(p,flip):
    assert digest(base/p)==by_path[p]['sha256']
    im=cv.imdecode(np.frombuffer((base/p).read_bytes(),np.uint8),0)
    assert im.shape==(640,640)
    return dict(boxes=[b for _,b in labels[by_path[p]['member']]],features=[features(im,i) for i in range(1+flip)])
targets={}
for x in holds:
    g=x['group']
    if g in direct or x['visual'] not in ('opening_candidate',''):
        continue
    variants=[r['path'] for r in items if r['screened_group']==g]
    p=reps[g]['path'] if g in reps else min(variants,key=lambda p:('augmented' in p,p))
    targets[g]=(x['case'] or 'Sew'+str(len(targets)+1),p,load(p,True))
assert len(targets)==7
geometry=[]
for other,r in pilot.items():
    b=load(r['path'],False)
    for g,(case,p,a) in targets.items():
        score=max(compare(a,b,i) for i in (0,1))
        geometry.append(dict(case=case,pilot=r['id'],points=score[0],outside=score[1],area_pct=score[2]))
write('geometry.csv',geometry)
result=[]
for g,(case,p,a) in targets.items():
    near=[]
    k=key(p)
    for other,r in pilot.items():
        t=key(r['path'])
        if t and k and t[0]==k[0]:
            gap=abs(k[1]-t[1])
            if k[0]=='time':
                gap=int(gap.total_seconds())
            if gap<=(30 if k[0]=='time' else 2):
                near.append(r['id']+'('+str(gap)+')')
    flags=[x['pilot'] for x in geometry if x['case']==case and x['points']>=8]
    seen={g}
    todo=[g]
    while todo:
        for v in links[todo.pop()]:
            if v not in seen:
                seen.add(v)
                todo.append(v)
    result.append(dict(case=case,group=g,path=p,pilot_links=' '.join(sorted(pilot[o]['id'] for o in links[g] if o in pilot)),
                       near=' '.join(sorted(near)),geometry=' '.join(flags),reachable_direct_flags=len(seen&direct),authorized_for_fit='no'))
    print(case,Path(p).name[:20],near,flags,len(seen&direct))
write('triage.csv',result)
