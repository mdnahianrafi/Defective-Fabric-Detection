from pathlib import Path
import csv
import numpy as np
from scipy.fft import dctn
from PIL import Image,ImageOps
def read(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
base=Path('../../../Dataset Images/Dataset_for_Model')
c=read('candidates.csv')
a=read('../reconciliation_821m/fold_full_train.csv')+read('../reconciliation_821m/fold_full_held.csv')
l=read('../feasibility_821k/liu.csv')
inv=read('../reconstruction_821j/inventory.csv')
ref=[r for r in a if r['source']=='Pathirana']+[r for r in inv if r['source']=='Pathirana' and r['status'] in ('protected','reviewed val')]+[r for r in l if r['status']!='fresh unknown']+c
ref=list({r['path']:r for r in ref}.values())
def code(im):
 v=dctn(np.asarray(im,dtype=float),norm='ortho')[:8,:8].ravel()[1:]
 return v>np.median(v)
def variants(path):
 with Image.open(base/path) as im:
  im=im.convert('L').resize((32,32),Image.Resampling.LANCZOS)
  return [code(j.rotate(k)) for j in (im,ImageOps.mirror(im)) for k in (0,90,180,270)]
codes=np.array([variants(r['path']) for r in ref])
with open('nearest.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['id','neighbor','distance','path'])
 for r in c:
  d=np.count_nonzero(codes!=variants(r['path'])[0],axis=2).min(axis=1)
  indices=[j for j in np.argsort(d) if r['path']!=ref[j]['path']][:3]
  for j in indices:w.writerow([r['id'],ref[j].get('id') or ref[j].get('case') or ref[j].get('status'),d[j],ref[j]['path']])
