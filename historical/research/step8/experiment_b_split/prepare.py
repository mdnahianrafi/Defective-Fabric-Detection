import csv, hashlib, io, json
from pathlib import Path
from PIL import Image,ImageDraw
from collections import Counter
def read(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
def sha(s):return hashlib.sha256(s).hexdigest()
base=Path('../../../Dataset Images/Dataset_for_Model')
a=read('../reconciliation_821m/fold_full_train.csv')+read('../reconciliation_821m/fold_full_held.csv')
liu=read('../feasibility_821k/liu.csv')
reserved=json.loads(Path('../../step7/evaluation_lock/manifest_v2.json').read_text())['items']
protected={r['sha256'] for r in reserved}
used=protected|{r['sha256'] for r in a}|{r['sha256'] for r in liu if r['status']!='fresh unknown'}
groups={r[k] for r in a for k in ('group','unit','component')}|{r['group'] for r in liu if r['status']!='fresh unknown'}
def rank(r):return sha(('20261213|B|'+r['sha256']).encode())
rows=[]
def add(r,pool):
 assert r['sha256'] not in used and r['group'] not in groups
 used.add(r['sha256']);groups.add(r['group'])
 rows.append(dict(id=f'B{len(rows)+1:03}',pool=pool,path=r['path'],sha256=r['sha256'],group=r['group']))
for texture in ('lattice','printed'):
 q=[r for r in liu if r['texture']==texture and r['status']=='fresh unknown' and not any(int(r[k]) for k in ('near_reviewed','near_excluded','near_photo_plan'))]
 for pool,n in [('Liu train candidate',20),('Liu clean test candidate',16)]:
  for r in sorted((r for r in q if r['sha256'] not in used and r['group'] not in groups),key=rank)[:n]:add(r,pool)
inv=read('../reconstruction_821j/inventory.csv')
for r in sorted(inv,key=rank):
 if r['source']!='Pathirana' or r['sha256'] in used or r['group'] in groups:continue
 if any(int(r[k]) for k in ('links_reserved','links_val','links_train')) or r['prior_hold'] or r['prior_pilot'] or r['linked_groups'] not in ('','0'):continue
 if r['status']=='needs whole-photo review' and '/stain/' in r['path']:add(r,'Pathirana fresh test candidate')
 elif r['status']=='reviewed val' and '/defect_free/' in r['path']:add(r,'Pathirana prior validation only')
assert len(rows)==102
for page in range(4):
 sheet=Image.new('RGB',(1250,((min(30,len(rows)-30*page)+4)//5)*190),'#182c34')
 d=ImageDraw.Draw(sheet)
 for n,r in enumerate(rows[30*page:30*page+30]):
  raw=(base/r['path']).read_bytes()
  assert sha(raw)==r['sha256']
  im=Image.open(io.BytesIO(raw)).convert('RGB')
  im.thumbnail((248,170))
  x,y=n%5*250,n//5*190
  sheet.paste(im,(x,y+18))
  d.text((x,y),r['id'],fill='white')
 sheet.save(f'panel_{page+1}.jpg',quality=93)
with open('candidates.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(Counter(r['pool'] for r in rows))
