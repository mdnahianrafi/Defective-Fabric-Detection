import csv,io,json,zipfile,hashlib
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
import torch
torch.set_num_threads(4)
p=Path('D:/suits/epoch_0050.pt')
z=zipfile.ZipFile('Experiment_A_50_epochs_results.zip')
assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(z.read('epoch_0050.json'))['hashes']['.pt']
m=YOLO(p)
a=zipfile.ZipFile('../reconciliation_821m/Fabric_Detection_821M.zip')
rows=list(csv.DictReader(io.StringIO(a.read('fold_full_held.csv').decode())))
for size in (640,960):
 out={}
 for row in rows:
    key=row['case']
    raw=a.read('pool/'+key+'.jpg')
    assert hashlib.sha256(raw).hexdigest()==row['sha256']
    result=m.predict(Image.open(io.BytesIO(raw)).convert('RGB'),imgsz=size,conf=.05,max_det=100,device='cpu',verbose=False)[0]
    out[key]=[dict(type=m.names[int(k)],xyxy=[x,y,u,v],score=s) for x,y,u,v,s,k in result.boxes.data.tolist() if x<u and y<v]
 Path(f'inference_{size}.json').write_text(json.dumps(out,indent=2))
 print(size,flush=True)
