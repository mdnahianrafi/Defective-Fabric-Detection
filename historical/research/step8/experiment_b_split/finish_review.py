import csv,json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw
def read(p):return list(csv.DictReader(open(p,newline='')))
def save(name,rows):
 with open(name,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
base=Path('../../../Dataset Images/Dataset_for_Model')
r=read('screened_split.csv')
extra={'B031':'Contrasting loose strand inside check','B039':'Small bright fiber near top','B055':'Two dark curved fibers on bright region','B056':'Scattered dark fibers or debris','B065':'One isolated dark mark in a pale square'}
out=[]
for x in r[:72]:
 raw=(base/x['path']).read_bytes()
 assert hashlib.sha256(raw).hexdigest()==x['sha256'] and Image.open(base/x['path']).size==(420,570)
 reason=extra.get(x['id'],x['reason'] if x['decision']=='hold' else '')
 out.append(dict(**x,native_decision='hold' if reason else 'visual clean',native_reason=reason or 'No distinct target defect visible at original resolution.'))
save('liu_native_review.csv',out)
# Rectangles estimated on the inspected 1000-pixel previews and converted to original coordinates.
draft={
'B081':([(118,363,305,464)],'Main textured mark and adjoining faint tail. Top-edge spot and faint arc unresolved.'),
'B086':([(402,0,669,138),(264,602,500,772),(442,551,605,623)],'Three main regions. Check adjoining streaks and whether the lower marks connect.'),
'B090':([(97,536,225,658)],'Diffuse lower-left spot. Inspect tiny isolated speck above separately.'),
'B092':([(854,544,955,627)],'Right-side transfer-like mark. Faint extension toward frame edge unresolved.'),
'B093':([(118,327,239,527),(222,443,280,556),(553,394,657,590),(80,780,123,852),(174,876,211,938),(719,924,750,978)],'Multiple regions with weak trails. Check lower-right grouping and whether two left regions connect.'),
'B095':([(462,111,575,493)],'Curved dark residue. Confirm faint continuation and distinguish from a crease or thread.')}
boxes=[]
for x in r:
 if x['id'] not in draft:continue
 im=Image.open(base/x['path']).convert('RGB')
 preview=Image.open(x['id']+'.png')
 regions,note=draft[x['id']]
 coords=[[round(a*im.width/preview.width if i%2==0 else a*im.height/preview.height) for i,a in enumerate(rect)] for rect in regions]
 d=ImageDraw.Draw(im)
 for idx,(l,t,u,v) in enumerate(coords,1):
  assert 0<=l<u<=im.width and 0<=t<v<=im.height
  d.rectangle((l,t,u-1,v-1),outline='#00e6e6',width=5)
  d.text((l+5,max(0,t-16)),str(idx),fill='#007171',stroke_width=1,stroke_fill='white')
 im.thumbnail((1000,1000));im.save(x['id']+'_draft.png')
 boxes.append(dict(id=x['id'],path=x['path'],sha256=x['sha256'],target='visible_stain candidate',xyxy=json.dumps(coords),status='draft only',notes=note))
save('pathirana_draft_boxes.csv',boxes)
inventory=[x for x in read('../reconstruction_821j/inventory.csv') if x['source']=='Pathirana' and '/defect_free/' in x['path']]
assert {x['path'] for x in inventory}=={p.relative_to(base).as_posix() for p in (base/'Non_Defective_Fabric/defect_free').glob('*') if p.is_file()}
save('pathirana_clean_custody.csv',inventory)
from collections import Counter
print(Counter((x['pool'],x['native_decision'],x['path'].split('/')[1]) for x in out))
print(sum(len(json.loads(x['xyxy'])) for x in boxes))
for x in inventory:
 if x['status']=='other prior or similarity hold':
  print(x['path'],*[x[k] for k in ('prior_hold','linked_groups','links_reserved','links_val','links_train')])
