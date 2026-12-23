"""Offline audit of the saved validation predictions. No checkpoint execution."""
from pathlib import Path
from zipfile import ZipFile
import base64,csv,hashlib,json,math,io
import yaml
D=Path(__file__).resolve().parent
P=D.parent
run=P/'Pilot_02_20261214_111756.zip'
data=P/'pathirana_pilot_02.zip'
def sha(b):
    return hashlib.sha256(b).hexdigest()
def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def iou(b,t):
    intersection=area([max(b[0],t[0]),max(b[1],t[1]),min(b[2],t[2]),min(b[3],t[3])])
    return intersection/(area(b)+area(t)-intersection)
def save(name,records):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
if not __debug__:
    raise RuntimeError('Enable checks')
with ZipFile(run) as z,ZipFile(data) as src:
    assert z.testzip() is None and src.testzip() is None
    env=json.loads(z.read('environment.json'))
    assert sha(data.read_bytes())==env['dataset_sha256']=='736e1b03c69bfc1b44a52574472d7c22ac4aea3ca7c7063cbd3b663bd7c1c949'
    assert sha(z.read('smoke/weights/last.pt'))==env['last_sha256']
    assert z.read('manifest.csv')==src.read('manifest.csv')==(P/'manifest.csv').read_bytes()
    assert z.read('data.yaml')==src.read('data.yaml')
    args=yaml.safe_load(z.read('smoke/args.yaml'))
    assert (args['epochs'],args['seed'],args['imgsz'],args['batch'],args['optimizer'])==(1,20261213,640,4,'AdamW')
    records={r['case']:r for r in csv.DictReader(io.StringIO(z.read('manifest.csv').decode())) if r['split']=='val'}
    preds=json.loads(z.read('validation_predictions.json'))
    assert preds.keys()==records.keys() and len(records)==7
    env.update(run_sha256=sha(run.read_bytes()),best_sha256=sha(z.read('smoke/weights/best.pt')))
    (D/'verified_run.json').write_text(json.dumps(env,indent=2))
    summary=[]
    details=[]
    samples=[]
    for k,r in records.items():
        w,h=int(r['width']),int(r['height'])
        truth=json.loads(r['xyxy'])
        raw=preds[k]
        assert len(raw)<=100 and all(raw[j][4]>=raw[j+1][4] for j in range(len(raw)-1))
        free=set(range(len(truth)))
        valid=[]
        for rank,b in enumerate(raw,1):
            x,y,u,v,s,c=b
            assert 0<=x<=u<=w and 0<=y<=v<=h and 0<=s<=1 and c==0
            best=max((iou(b,t) for t in truth),default=0)
            match=None
            if area(b)>0:
                valid.append((rank,b,best))
                if free:
                    j=max(sorted(free),key=lambda i:iou(b,truth[i]))
                    if iou(b,truth[j])>=.5:
                        match=j+1
                        free.remove(j)
            details.append(dict(case=k,rank=rank,score=s,area=area(b),max_iou=best,matched_reference=match,xyxy=b[:4]))
        top=valid[0] if valid else None
        peak=max(valid,key=lambda t:t[2]) if valid and truth else None
        row=dict(case=k,truth=len(truth),saved=len(raw),zero_area=len(raw)-len(valid),valid=len(valid),
                 first_valid_rank=top[0] if top else None,score=round(top[1][4],5) if top else None,
                 top_iou=round(top[2],4) if top and truth else None,best_iou=round(peak[2],4) if peak else None,
                 best_rank=peak[0] if peak else None,hits=len(truth)-len(free),misses=len(free),
                 above_025=sum(b[4]>=.25 for _,b,_ in valid))
        summary.append(row)
        buf=src.read('images/val/'+k+'.jpg')
        assert sha(buf)==r['sha256']
        samples.append(dict(**row,w=w,h=h,truth_boxes=truth,boxes=[b for _,b,_ in valid],src=base64.b64encode(buf).decode()))
save('cases.csv',summary)
save('detections.csv',details)
for r in summary:print(*r.values())
print('zero-area',sum(r['zero_area'] for r in summary),'hits',[(x['case'],x['rank'],x['score']) for x in details if x['matched_reference']])
if (D/'viewer.in').exists():
    (D/'REVIEW.html').write_text((D/'viewer.in').read_text(encoding='utf8').replace('__DATA__',json.dumps(samples)),encoding='utf8')
