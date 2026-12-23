import csv,json,zipfile,io,hashlib
from PIL import Image,ImageDraw
from pathlib import Path
root=Path(__file__).resolve().parent
p=root.parent/'review_821p'
keys={r['case']:r['sha256'] for r in csv.DictReader(open(p/'key.csv'))}
rows=[r for r in csv.DictReader(open(p/'agreement.csv')) if int(r['old_only'])+int(r['new_only'])]
rows.sort(key=lambda r:(bool(int(r['old']) and int(r['new'])),r['id']))
z=zipfile.ZipFile(root.parent/'reconciliation_821m/Fabric_Detection_821M.zip')
tiles=[]
for r in rows:
 raw=z.read('pool/'+r['case']+'.jpg')
 assert hashlib.sha256(raw).hexdigest()==keys[r['case']]
 im=Image.open(io.BytesIO(raw)).convert('RGB')
 pairs=json.loads(r['pairs_old_new_iou'])
 for k,col in enumerate(['original','reviewed']):
  for j,(x,y,u,v) in enumerate(json.loads(r[col]),1):
   if any(pair[k]==j for pair in pairs):continue
   label=r['id']+' '+'AB'[k]+str(j)
   pad=max(50,int(max(u-x,v-y)*.19))
   l,t=max(0,x-pad),max(0,y-pad)
   patch=im.crop((l,t,min(im.width,u+pad),min(im.height,v+pad)))
   s=min(266/patch.width,238/patch.height)
   tile=Image.new('RGB',(270,260),'#172732')
   tile.paste(patch.resize((round(patch.width*s),round(patch.height*s))),(2,20))
   d=ImageDraw.Draw(tile)
   d.text((4,2),label+'   '+str(u-x)+' x '+str(v-y),fill='white')
   d.rectangle((2+(x-l)*s,20+(y-t)*s,1+(u-l)*s,19+(v-t)*s),outline=['cyan','orange'][k])
   tiles.append(tile)
assert len(tiles)==40
for page in range(2):
 sheet=Image.new('RGB',(1350,1040))
 for i,tile in enumerate(tiles[page*20:page*20+20]):sheet.paste(tile,(i%5*270,i//5*260))
 sheet.save(root/f'details{page+1}.png')
sheet=Image.new('RGB',(1400,1500),'#172732')
for i,r in enumerate(rows):
 im=Image.open(io.BytesIO(z.read('pool/'+r['case']+'.jpg'))).convert('RGB')
 w,h=im.size
 im.thumbnail((344,274))
 x,y=i%4*350,i//4*300
 sheet.paste(im,(x,y+20))
 d=ImageDraw.Draw(sheet)
 d.text((x,y),r['id']+' '+r['case'],fill='white')
 for k,col in enumerate(['original','reviewed']):
  for j,b in enumerate(json.loads(r[col]),1):
   if any(pair[k]==j for pair in json.loads(r['pairs_old_new_iou'])):continue
   box=[(x if a%2==0 else y+20)+n*(im.width/w if a%2==0 else im.height/h) for a,n in enumerate(b)]
   d.rectangle(box,outline=['cyan','orange'][k])
sheet.save(root/'context.png')
import base64
assert sum(int(r['old_only']) for r in rows)==22 and sum(int(r['new_only']) for r in rows)==18
assert len(rows)==17
notes={s.split(' / ')[0][1:]:s.split('|')[2] for s in (root/'REPORT.md').read_text(encoding='utf-8-sig').splitlines() if s.startswith('|R')}
data=[]
for r in rows:
 a,b=json.loads(r['original']),json.loads(r['reviewed'])
 pairs=json.loads(r['pairs_old_new_iou'])
 assert len(a)-len(pairs)==int(r['old_only']) and len(b)-len(pairs)==int(r['new_only'])
 raw=z.read('pool/'+r['case']+'.jpg')
 data.append(dict(name=r['id']+' / '+r['case'],note=notes[r['id']].replace('**',''),boxes=[a,b],pairs=pairs,photo=base64.b64encode(raw).decode()))
assert len(notes)==len(data)
(root/'Compare.html').write_text((root/'template.html').read_text(encoding='utf-8-sig').replace('__DATA__',json.dumps(data)),encoding='utf8')
