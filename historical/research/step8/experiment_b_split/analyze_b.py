import csv,hashlib,io,json,zipfile
from pathlib import Path
d=next(Path('yolo_50_v1').glob('yolo26n*'))
p=d/'epoch_0050.json'
mark=json.loads(p.read_text())
assert mark['epoch']==50
for e,h in mark['hashes'].items():assert hashlib.sha256(p.with_suffix(e).read_bytes()).hexdigest()==h
with open(p.with_suffix('.csv')) as f: history=list(csv.DictReader(f))
assert [int(r['epoch']) for r in history]==list(range(1,51))
with zipfile.ZipFile('Fabric_Experiment_B.zip') as z:
 with open(z.filename,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==mark['config']['data']
 exec(compile(z.read('metrics.py'),'metrics.py','exec'),scope:={})
 rows=list(csv.DictReader(io.StringIO(z.read('fold_full_held.csv').decode())))
 names=json.loads(z.read('classes.json'))
with zipfile.ZipFile('../results_821n/Experiment_A_50_epochs_results.zip') as z:a=json.loads(z.read('predictions.json'))
a.update(json.loads(Path('A_Liu_predictions.json').read_text()))
b=json.loads((d/'predictions.json').read_text())
saved=json.loads(Path('yolo_50_v1/full_metrics.json').read_text())['by_source']
assert set(a)==set(b)=={r['case'] for r in rows}
keys=('TP','TN','FP','FN','actual_boxes','predicted_boxes','matched_boxes','correctly_typed')
def matched(r,out):
 truth=json.loads(r['xyxy']); left=set(range(len(truth))); hits=set()
 for p in sorted(out,key=lambda p:-p['score']):
    if p['score']<.25:continue
    overlap,i=max(((scope['iou'](p['xyxy'],truth[i]),i) for i in left),default=(0,None))
    if overlap>=.5:hits.add(i+1);left.remove(i)
 return hits
out=[]
for source in ('Liu','Pathirana'):
 subset=[r for r in rows if r['source']==source]
 for label,preds in [('A',a),('B',b)]:
    m=scope['score'](subset,{r['case']:preds[r['case']] for r in subset},names)
    if label=='B':assert all(m[k]==saved[source][k] for k in keys)
    print(source,label,{k:m[k] for k in keys})
 for r in subset:
    k=r['case'];x,y=matched(r,a[k]),matched(r,b[k])
    out.append(dict(source=source,case=k,target=r['target'],a_boxes=len(a[k]),b_boxes=len(b[k]),a_matched=len(x),b_matched=len(y),gained=json.dumps(sorted(y-x)),lost=json.dumps(sorted(x-y))))
with open('A_B_cases.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print('Image decisions changed',[(r['case'],r['target'],bool(r['a_boxes']),bool(r['b_boxes'])) for r in out if bool(r['a_boxes'])!=bool(r['b_boxes'])])
print('Box changes',sum(len(json.loads(r['gained'])) for r in out),sum(len(json.loads(r['lost'])) for r in out))
print('seconds',history[-1]['time'],'start and end loss',[(r['train/box_loss'],r['train/cls_loss']) for r in (history[0],history[-1])])
