import ast,csv,hashlib,io,json,zipfile
from pathlib import Path
from PIL import Image
import torch
from ultralytics import YOLO
D=Path(__file__).resolve().parent
torch.set_num_threads(4)
p=Path('D:/suits/epoch_0050.pt')
with zipfile.ZipFile(D.parent/'results_821n/Experiment_A_50_epochs_results.zip') as a:
 assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(a.read('epoch_0050.json'))['hashes']['.pt']
with zipfile.ZipFile(D/'Fabric_Experiment_B.zip') as z:
 model=YOLO(p)
 rows=[r for r in csv.DictReader(io.StringIO(z.read('fold_full_held.csv').decode())) if r['source']=='Liu']
 pred={}
 for r in rows:
    raw=z.read('pool/'+r['case']+'.jpg')
    assert hashlib.sha256(raw).hexdigest()==r['sha256']
    result=model.predict(Image.open(io.BytesIO(raw)).convert('RGB'),imgsz=640,conf=.25,max_det=100,device='cpu',verbose=False)[0]
    pred[r['case']]=[dict(type=model.names[int(k)],xyxy=[x,y,u,v],score=s) for x,y,u,v,s,k in result.boxes.data.tolist() if x<u and y<v]
 print('A Liu false alarms',sum(map(bool,pred.values())),'of',len(rows))
(D/'A_Liu_predictions.json').write_text(json.dumps(pred,indent=2))
