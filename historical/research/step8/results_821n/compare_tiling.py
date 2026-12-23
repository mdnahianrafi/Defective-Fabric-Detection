"""Compare full-image inference with full image plus four overlapping crops."""
import csv, hashlib, io, json, math, statistics, time, zipfile
from pathlib import Path
from PIL import Image
import torch
from ultralytics import YOLO

torch.set_num_threads(4)
assert torch.get_num_threads()==4
with zipfile.ZipFile('Experiment_A_50_epochs_results.zip') as archive:
    marker=json.loads(archive.read('epoch_0050.json'))
weights=Path('D:/suits/epoch_0050.pt')
assert hashlib.sha256(weights.read_bytes()).hexdigest()==marker['hashes']['.pt']
model=YOLO(weights)
dataset=zipfile.ZipFile('../reconciliation_821m/Fabric_Detection_821M.zip')
exec(compile(dataset.read('metrics.py'),'metrics.py','exec'),scope:={})
rows=list(csv.DictReader(io.StringIO(dataset.read('fold_full_held.csv').decode())))

def predict(image,left=0,top=0):
    result=model.predict(image,imgsz=640,conf=.25,max_det=100,device='cpu',verbose=False)[0]
    return [dict(type=model.names[int(k)],xyxy=[x+left,y+top,u+left,v+top],score=s)
            for x,y,u,v,s,k in result.boxes.data.tolist() if x<u and y<v]

def merge(boxes):
    kept=[]
    for p in sorted(boxes,key=lambda p:-p['score']):
        if all(p['type']!=q['type'] or scope['iou'](p['xyxy'],q['xyxy'])<.5 for q in kept):
            kept.append(p)
    return kept[:100]

def matches(row, boxes):
    truth=json.loads(row['xyxy'])
    left=set(range(len(truth)))
    matched=set()
    for p in sorted(boxes,key=lambda p:-p['score']):
        overlap,i=max(((scope['iou'](p['xyxy'],truth[i]),i) for i in left),default=(0,None))
        if overlap>=.5:
            left.remove(i)
            matched.add(i)
    return matched

baseline,candidate,details={},{},[]
predict(Image.new('RGB',(640,640)))
for row in rows:
    case=row['case']
    raw=dataset.read('pool/'+case+'.jpg')
    assert hashlib.sha256(raw).hexdigest()==row['sha256']
    im=Image.open(io.BytesIO(raw)).convert('RGB')
    start=time.perf_counter()
    base=predict(im)
    split=time.perf_counter()
    w,h=im.size
    cw,ch=math.ceil(.6*w),math.ceil(.6*h)
    tile_boxes=[]
    for left in (0,w-cw):
        for top in (0,h-ch):
            tile_boxes.extend(predict(im.crop((left,top,left+cw,top+ch)),left,top))
    combined=merge(base+tile_boxes)
    end=time.perf_counter()
    baseline[case],candidate[case]=base,combined
    a,b=matches(row,base),matches(row,combined)
    details.append(dict(case=case,base_ms=round(1000*(split-start),1),tiled_ms=round(1000*(end-start),1),
                        base_boxes=len(base),tiled_boxes=len(combined),base_matches=len(a),tiled_matches=len(b),
                        gained=json.dumps(sorted(i+1 for i in b-a)),lost=json.dumps(sorted(i+1 for i in a-b))))
with open('tiling_cases.csv','w',newline='') as file:
    writer=csv.DictWriter(file,fieldnames=list(details[0]))
    writer.writeheader()
    writer.writerows(details)
names=json.loads(dataset.read('classes.json'))
results={key:scope['score'](rows,boxes,names) for key,boxes in [('baseline',baseline),('tiled',candidate)]}
assert [results['baseline'][k] for k in ('TP','TN','FP','FN','matched_boxes','predicted_boxes')]==[26,5,1,7,39,49]
for key,boxes in [('baseline',baseline),('tiled',candidate)]:
    Path(f'tiling_{key}_predictions.json').write_text(json.dumps(boxes,indent=2))
Path('tiling_metrics.json').write_text(json.dumps(results,indent=2))
for key,r in results.items():
    print(key,{k:r[k] for k in ('TP','TN','FP','FN','matched_boxes','predicted_boxes','correctly_typed')})
print('median milliseconds',*[statistics.median(r[k] for r in details) for k in ('base_ms','tiled_ms')])
print('changed',[(r['case'],r['gained'],r['lost']) for r in details if r['gained']!='[]' or r['lost']!='[]'])
