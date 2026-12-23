from pathlib import Path
import json,csv,re,collections
D=Path(__file__).resolve().parent
S=D.parent
R=S.parent
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def load(p):return json.loads(p.read_bytes())
def save(name,items):
 with (D/name).open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(items[0]))
    w.writeheader()
    w.writerows(items)
inv={r['path']:r for r in rows(S/'scale_820/inventory.csv')}
bysha={r['sha256']:r for r in inv.values()}
alloc=load(S/'recovery_821c/strict/allocation.json')
a={r['case']:r for r in alloc}
read=lambda p:rows(S/p)
parent={}
def find(x):
 while x in parent:x=parent[x]
 return x
def join(x,y):
 u,v=sorted([find(x),find(y)])
 if u!=v:parent[v]=u
for e in read('scale_820/similarity.csv'):join(e['left'],e['right'])
for r in alloc:join(r['group'],'unit_'+r['unit'])
key={r['case']:r['group'] for r in read('review_g/key.csv')}
for r in read('calibration_821d/human_pairs.csv'):
 if r['truth']=='same':join(key[r['a']],key[r['b']])
for e in read('split_821/inspect.csv'):
 if e['a'] in a and e['b'] in a:join(a[e['a']]['group'],a[e['b']]['group'])
blocked={find(r['group']) for r in read('scale_820/inventory.csv') if r['status'] in ('protected','paired reserve')}
valid={find(r['group']) for r in alloc if r['role'] in ('valid','validation_816','validation_817')}
events=collections.defaultdict(list)
def add(h,k,t,n,uncertain=False):
 assert h in bysha
 events[h].append((k,t,n,uncertain))
for step,ids,p in [(3,rows(R/'step3/custody_only/sample_key.csv'),R/'step3/submissions/4c8b3a4a09fc/reviewer_A_labels_original.json'),(6,load(R/'step6/custody_only/sample_key.json')['records'],R/'step6/submissions/718cd5ae5f2b/step6_reviewer_A_labels (3).json')]:
 for item in ids:
    k=item['image_id']
    r=load(p)['records'].get(k,{})
    for t in ['hole','tear']:
        objs=[o for o in r.get('objects',[]) if o['label']==t+'_candidate']
        if objs:add(inv[item['path']]['sha256'],'R'+k[-4:],t,len(objs),any(o['uncertain']!='no' for o in objs))
for r in read('reconciliation/priority_decisions.csv'):
 t=r['latest_choice'].lower()
 if t in ('hole','tear'):add(r['image_sha256'],r['case']+' site',t,0)
paths=sorted(S.glob('*/step_8*review*.json'))
for p in paths:
 if p.parent.name in ('reconciliation','review_g') or 'pending' in p.name or p.name=='step_8_17_review.json':continue
 for r in load(p)['answers']:
    types=[b['type'].lower() for b in r['boxes']]
    if r['id']=='Q11' and 'tear' in r['notes']:types=['tear']
    if 'hole' in r.get('first',[]) and 'hole' not in types:add(r['sha256'],r['id'],'sewing_error',0)
    for t in ('hole','tear'):
        if t in types:add(r['sha256'],r['id'],t,types.count(t))
out=[]
for h,ev in events.items():
 i=bysha[h]
 g=i['group']
 k,t,n,u=ev[-1]
 role=next((r['role'] for r in alloc if r['sha256']==h),'outside')
 out.append(dict(id=k,source=i['source'],label=t,matching_boxes=max(b for _,l,b,_ in ev if l==t),uncertain=any(e[3] for e in ev),prior=i['prior_pilot'],status=i['status'],reserved_link=find(g) in blocked,role=role,group=g,sha256=h,history=json.dumps(ev)))
 print(k,t,out[-1]['matching_boxes'],out[-1]['uncertain'],i['source'],i['status'],i['prior_pilot'],find(g) in blocked,role)
save('history.csv',out)
print(len(out),len(set(r['group'] for r in out)),collections.Counter(r['label'] for r in out))
