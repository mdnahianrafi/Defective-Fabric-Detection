from screen import *
from collections import Counter
from PIL import ImageChops
z=zipfile.ZipFile(M/'Fabric_Detection_821M.zip')
m=list(csv.DictReader(open(D/'manifest.csv')))
for name in sorted(set(r['target'] for r in m)):
 rows=[r for r in m if r['target']==name]
 def mono(r):
  a,b,c=Image.open(io.BytesIO(z.read('pool/'+r['case']+'.jpg'))).convert('RGB').split()
  return not (ImageChops.difference(a,b).getbbox() or ImageChops.difference(b,c).getbbox())
 print(name,len(rows),len(set(r['unit'] for r in rows)),sum(int(r['boxes']) for r in rows),sum(mono(r) for r in rows),len(set(r['sha256'] for r in rows)))
print(len(set(r['unit'] for r in m)),len(set(r['component'] for r in m)))
