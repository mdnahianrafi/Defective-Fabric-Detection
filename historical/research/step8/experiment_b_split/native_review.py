import csv,collections
from PIL import Image,ImageDraw
from pathlib import Path
r=list(csv.DictReader(open('screened_split.csv')))
b=Path('../../../Dataset Images/Dataset_for_Model')
l=[x for x in r if x['pool'].startswith('Liu')]
for p in range(12):
 s=Image.new('RGB',(1260,1180),'#202c34')
 for i,x in enumerate(l[p*6:p*6+6]):
  left,top=i%3*420,i//3*590
  s.paste(Image.open(b/x['path']),(left,top+20))
  ImageDraw.Draw(s).text((left+4,top+2),x['id'],fill='white')
 s.save(f'native_{p+1:02}.png')
q=[x for x in r if x['decision']=='positive review candidate']
for x in q:
 im=Image.open(b/x['path']).convert('RGB')
 print(x['id'],x['path'],im.size)
 im.thumbnail((1000,1000))
 im.save(x['id']+'.png')
inv=list(csv.DictReader(open('../reconstruction_821j/inventory.csv')))
print(collections.Counter((x['status'],x['prior_pilot'],x['prior_hold']) for x in inv if x['source']=='Pathirana' and '/defect_free/' in x['path']))
print('candidates',[(x['path'],x['status'],x['group']) for x in inv if x['source']=='Pathirana' and '/defect_free/' in x['path'] and x['status'] not in ('protected','reviewed val','reviewed train')])
