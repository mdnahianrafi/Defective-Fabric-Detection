"""Rebuild a blocked Study 3 input bundle. Run locally without -O."""
import sys, json, csv, hashlib, zipfile, io
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image, ImageOps
O=Path(__file__).resolve().parent
J=O.parents[1]
sys.path.insert(0,str(J/'scene_check'))
from links import G, bad, excluded, by_path, inv, read, PHOTOS, S, R, A, nx
assert __debug__
D=J/'study3_development'
digest=lambda b:hashlib.sha256(b).hexdigest()
lock=R/'step7/evaluation_lock/manifest_v2.json'
assert digest(lock.read_bytes())==lock.with_suffix('.sha256').read_text().split()[0]
old=S/'matched_818'
assert digest((old/'validation.json').read_bytes())==json.loads((old/'lock.json').read_bytes())['validation.json']
arms=[read(D/'liu'/f'{a}_candidates.csv') for a in ('baseline','diverse')]
rows={r['case']:r for arm in arms for r in arm}
assert len(rows)==1066 and all(len(a)==1051 and all(rows[r['case']]==r for r in a) for a in arms)
for arm,kind in zip(arms,['lattice','printed']):
 assert len({r['case'] for r in arm})==1051 and Counter(r['target']=='background' for r in arm)=={True:90,False:961}
 slots=[r for r in arm if r['role']!='shared']
 assert len(slots)==15 and all(r['source']=='Liu' and r['target']=='background' and '/'+kind+'/' in r['path'] for r in slots)
panel=read(D/'development_panel.csv')
assert [{k:x[k] for k in y} for x,y in zip(panel,read(D/'historical_references.csv'))]==read(D/'historical_references.csv')
assert len(panel)==28 and sum(len(json.loads(r['xyxy'])) for r in panel)==20
groups={r['group'] for r in rows.values()}
components={g:min(c) for c in nx.connected_components(G) for g in c}
cc=lambda r:components[r['group']]
used={cc(r) for r in rows.values()}
hold={c for c,r in rows.items() if cc(r) in {cc(p) for p in panel}}
print('panel component holds',hold)
assert len(hold)==3 and all(rows[c]['role']=='shared' for c in hold)
assert not groups & bad and all(r['group'] not in bad and r['sha256'] not in excluded for r in list(rows.values())+panel)
pilots=S/'experiment_b_split'
prior={}
for f in ['train','held']:
 prior[f]={x['sha256'] for x in read(S/f'reconciliation_821m/fold_full_{f}.csv')}
 with zipfile.ZipFile(pilots/'Fabric_Experiment_B.zip') as z:
  b=list(csv.DictReader(io.StringIO(z.read(f'fold_full_{f}.csv').decode())))
  prior['B_'+f]={x['sha256'] for x in b}
for k,v in prior.items():print(k,'Pathirana overlaps',[r['case'] for r in panel if r['sha256'] in v])
stress=[]
for x in read(pilots/'liu_native_review.csv'):
 if x['pool']!='Liu clean test candidate' or x['native_decision']!='visual clean':continue
 assert x['sha256'] in prior['B_held']
 if cc(x) in used or cc(x) in {cc(r) for r in panel+stress}:
  print('stress hold',x['id'],x['path'])
  continue
 stress.append(dict(case=x['id'],path=x['path'],group=x['group'],sha256=x['sha256'],source='Liu',target='background',xyxy='[]',role='stress'))
print('stress',Counter(x['path'].split('/')[1] for x in stress))
boxes=defaultdict(list)
for x in read(A/'expanded_boxes.csv'):
 if x['case'] in rows:
  assert rows[x['case']]['target']==x['target']
  boxes[x['case']].append([float(x[k]) for k in ('x','y','x2','y2')])
reviews={r['id']:r for r in json.loads((J/'review_results/Pathirana_review.json').read_bytes())['answers']}
census={r['path']:r for r in read(R/'step2/provisional_groups.csv')}
warnings={g for g in groups if set(G[g]) & bad}
cal=set()
multiplicity=Counter(map(cc,rows.values()))
for target,n in [('background',10),('visible_stain',20)]:
 pool=sorted([r for r in rows.values() if r['source']=='Pathirana' and r['target']==target and multiplicity[cc(r)]==1 and cc(r) not in {components.get(g) for g in bad}],key=lambda r:r['sha256'])
 assert len(pool)>=n
 cal.update(r['case'] for r in pool[:n])
data=[]
seen=set()
with zipfile.ZipFile(O/'inputs.tmp','w') as z:
 for r in list(rows.values())+panel+stress:
  c=r['case']
  assert r['group']==by_path[r['path']]
  raw=(PHOTOS/r['path']).read_bytes()
  assert digest(raw)==r['sha256']==census[r['path']]['sha256'],c
  im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
  w,h=im.size
  px=digest(str(im.size).encode()+im.tobytes())
  assert px==census[r['path']]['pixel_sha256'] and px not in seen,c
  seen.add(px)
  if c in rows and r['source']=='Pathirana' and r['target']=='visible_stain' and not boxes[c]:
   a=reviews[c]
   assert a['sha256']==r['sha256'] and (w,h)==(a['width'],a['height']) and all(x['type']=='Stain' for x in a['boxes'])
   boxes[c]=[x['xyxy'] for x in a['boxes']]
  gt=json.loads(r['xyxy']) if 'xyxy' in r else boxes[c]
  assert bool(gt)==(r['target']!='background') and all(0<=l<u<=w and 0<=t<v<=h for l,t,u,v in gt), (c,w,h,gt)
  if c in hold: continue
  split=('cal' if c in cal else 'train') if c in rows else ('stress' if r in stress else 'panel')
  name='raw/'+c+Path(r['path']).suffix.lower()
  z.writestr(name,raw)
  data.append(dict(case=c,file=name,source=r['source'],sha256=r['sha256'],group=r['group'],component=cc(r),split=split,role=r['role'],texture=r['path'].split('/')[1] if r['source']=='Liu' else '',width=w,height=h,target=r['target'],boxes=gt,direct_warning=r['group'] in warnings))
 assert len({r['case'] for r in data})==len(data)
 assert len({(r['component'],r['split']) for r in data})==len({r['component'] for r in data})
 classes=json.loads((S/'reconciliation_821m/classes.json').read_bytes())
 assert {r['target'] for r in data if r['split']=='train'}==set(classes+['background'])
 z.writestr('manifest.json',json.dumps(dict(released=False,classes=classes,items=data,schedule=read(O.parent/'schedule.csv'))))
print(Counter((r['split'],r['role']) for r in data),Counter(r['source'] for r in data if r['direct_warning']))
with (O/'audit.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(data[0]))
 writer.writeheader()
 writer.writerows(data)
(O/'inputs.tmp').replace(O/'inputs.zip')
