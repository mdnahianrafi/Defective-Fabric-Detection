import csv,json,io,zipfile
from pathlib import Path
from collections import Counter
z=zipfile.ZipFile('../reconciliation_821m/Fabric_Detection_821M.zip')
exec(compile(z.read('metrics.py'),'metrics.py','exec'),scope:={})
rows=list(csv.DictReader(io.StringIO(z.read('fold_full_held.csv').decode())))
names=json.loads(z.read('classes.json'))
out=[]
for size in (640,960):
 p=json.loads(Path(f'inference_{size}.json').read_text())
 for threshold in (.05,.10,.15,.20,.25):
    m=scope['score'](rows,p,names,threshold)
    out.append(dict(size=size,confidence=threshold,**{k:m[k] for k in ('TP','TN','FP','FN','matched_boxes','predicted_boxes','correctly_typed')}))
with open('inference_comparison.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
