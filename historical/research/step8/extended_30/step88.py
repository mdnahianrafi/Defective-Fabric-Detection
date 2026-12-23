from pathlib import Path
import csv, io, json, hashlib, zipfile
from PIL import Image
from collections import Counter

root = Path('/content')
archive = root/'pathirana_pilot_02.zip'
dataset = root/'pathirana_pilot_02'
expected = '736e1b03c69bfc1b44a52574472d7c22ac4aea3ca7c7063cbd3b663bd7c1c949'
def sha(data):
    return hashlib.sha256(data).hexdigest()
if not archive.exists():
    from google.colab import files
    uploaded=files.upload()
    assert archive.exists(), 'Upload pathirana_pilot_02.zip with its original filename'
assert sha(archive.read_bytes()) == expected, 'Wrong ZIP or upload incomplete'
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    sums=json.loads(z.read('checksums.json'))
    records=list(csv.DictReader(io.StringIO(z.read('manifest.csv').decode())))
    assert len(records)==len({r['group'] for r in records})==len({r['sha256'] for r in records})==35
    assert len(z.namelist())==73 and set(z.namelist())==set(sums)|{'checksums.json'}
    assert all(sha(z.read(n))==digest for n,digest in sums.items())
    for row in records:
        k=row['case']
        suffix=row['split']+'/'+k
        buf=z.read('images/'+suffix+'.jpg')
        assert sha(buf)==row['sha256']
        with Image.open(io.BytesIO(buf)) as im:
            im.load()
            w,h=im.size
        assert (w,h)==(int(row['width']),int(row['height']))
        true=json.loads(row['xyxy'])
        lines=z.read('labels/'+suffix+'.txt').decode().splitlines()
        assert len(lines)==len(true)==int(row['boxes'])
        for line,box in zip(lines,true):
            c,x,y,bw,bh=map(float,line.split())
            assert c==0 and 0<bw<=1 and 0<bh<=1
            coords=[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]
            assert max(abs(u-v) for u,v in zip(coords,box))<0.001
    counts=Counter((r['split'],int(r['boxes'])>0) for r in records)
    assert counts=={('train',True):15,('train',False):13,('val',True):3,('val',False):4}
    assert sum(int(r['boxes']) for r in records)==27
    if not dataset.exists():
        z.extractall(dataset)
    assert all(sha((dataset/n).read_bytes())==digest for n,digest in sums.items())
    for folder in ['images','labels']:
        assert {p.relative_to(dataset).as_posix() for p in (dataset/folder).rglob('*') if p.is_file() and p.suffix!='.cache'}=={n for n in sums if n.startswith(folder+'/')}
print('PASS — 28 train, 7 validation, 27 boxes. Class 0 = visible_stain.')


import torch, sys, subprocess
assert torch.cuda.is_available(), 'Connect a GPU runtime, then upload the ZIP to that runtime.'
print(torch.cuda.get_device_name(0), torch.__version__)
subprocess.check_call([sys.executable,'-m','pip','install','-q','ultralytics==8.4.236'])
import ultralytics
from ultralytics import YOLO
assert ultralytics.__version__=='8.4.236'


import time, platform, shutil
from datetime import datetime, timezone
import numpy as np
work=root/('Step_8_8_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
work.mkdir()
shutil.copy2(dataset/'manifest.csv',work/'manifest.csv')
shutil.copy2(dataset/'data.yaml',work/'data.yaml')
start=time.monotonic()
torch.cuda.reset_peak_memory_stats()
model=YOLO('yolo26n.pt')
weights=Path(model.ckpt_path)
meta=dict(dataset_sha256=expected,python=platform.python_version(),torch=torch.__version__,
          gpu=torch.cuda.get_device_name(0),ultralytics=ultralytics.__version__,initial_sha256=sha(weights.read_bytes()))
assert meta['initial_sha256']=='9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef', 'Unexpected pretrained weights'
model.train(data=str(dataset/'data.yaml'),project=str(work),name='stain30',device=0,
            epochs=30,patience=100,imgsz=640,batch=4,workers=0,seed=20261213,deterministic=True,
            optimizer='AdamW',lr0=0.001,weight_decay=0.0005,warmup_epochs=0,
            amp=False,cache=False,save=True,val=True,plots=True,rect=False,
            mosaic=0,mixup=0,copy_paste=0,fliplr=0,flipud=0,scale=0,translate=0,
            hsv_h=0,hsv_s=0,hsv_v=0)
run=Path(model.trainer.save_dir)
ckpt=run/'weights/last.pt'
assert ckpt.is_file() and (run/'results.csv').is_file()
meta.update(last_sha256=sha(ckpt.read_bytes()),seconds_training=time.monotonic()-start,
            peak_allocated_bytes=torch.cuda.max_memory_allocated())
(work/'environment.json').write_text(json.dumps(meta,indent=2))
print('Checkpoint saved',ckpt)

with (run/'results.csv').open() as f:
    history=[{k.strip():float(v) for k,v in row.items()} for row in csv.DictReader(f)]
assert [row['epoch'] for row in history]==list(range(1,31))
metric='metrics/mAP50-95(B)'
peak=max(history,key=lambda r:r[metric])
print('First peak AP50-95 epoch',peak['epoch'],'value',peak[metric])
for r in [history[i] for i in [0,4,9,14,19,24,29]]:
    print(int(r['epoch']),{k:v for k,v in r.items() if k.startswith(('metrics/','train/box','val/box'))})


"""Stain-only development diagnostics on saved native-coordinate predictions."""
import math,json

def overlap(box,ref):
    x,y,u,v=box[:4]
    a,b,c,d=ref
    area=max(0,min(u,c)-max(x,a))*max(0,min(v,d)-max(y,b))
    return area/((u-x)*(v-y)+(c-a)*(d-b)-area)

def assess(preds,records):
    val={r['case']:r for r in records if r['split']=='val'}
    assert set(preds)==set(val) and len(val)==7
    out={}
    for k,boxes in preds.items():
        r=val[k]
        w,h=int(r['width']),int(r['height'])
        refs=json.loads(r['xyxy'])
        free=set(range(len(refs)))
        candidates=[]
        rejected=[]
        for rank,box in enumerate(boxes,1):
            x,y,u,v,s,c=box
            assert all(map(math.isfinite,box)) and c==0 and 0<=s<=1
            if not (0<=x<u<=w and 0<=y<v<=h):
                rejected.append(rank)
                continue
            candidates.append((rank,box))
        hits=[]
        for rank,b in sorted(candidates,key=lambda t:-t[1][4]):
            if free:
                j=max(sorted(free),key=lambda j:overlap(b,refs[j]))
                if overlap(b,refs[j])>=0.5:
                    hits.append([rank,j+1,b[4],overlap(b,refs[j])])
                    free.remove(j)
        out[k]=dict(saved=len(boxes),cap_reached=len(boxes)>=100,invalid_ranks=rejected,
                    valid=len(candidates),references=len(refs),hits=hits,misses=len(free),
                    max_iou=max((overlap(b,t) for _,b in candidates for t in refs),default=None),
                    alarm_025=any(b[4]>=.25 for _,b in candidates))
    return dict(cases=out,invalid=sum(len(x['invalid_ranks']) for x in out.values()),
                saturated=sum(x['cap_reached'] for x in out.values()),
                hits_floor=sum(len(x['hits']) for x in out.values()),
                hits_025=sum(h[2]>=.25 for x in out.values() for h in x['hits']),
                negative_alarms_025=sum(x['alarm_025'] for x in out.values() if not x['references']))

photos=sorted((dataset/'images/val').glob('*.jpg'))
for tag in ('last','best'):
    path=run/'weights'/f'{tag}.pt'
    check=YOLO(str(path))
    assert check.names=={0:'visible_stain'}
    raw={}
    for p in photos:
        r=check.predict(source=str(p),imgsz=640,rect=False,device=0,conf=0.001,max_det=100,verbose=False)[0]
        raw[p.stem]=r.boxes.data.cpu().tolist()
    dest=work/f'{tag}_predictions.json'
    dest.write_text(json.dumps(raw,allow_nan=False))
    stats=assess(raw,records)
    assert stats==assess(json.loads(dest.read_text()),records)
    stats['checkpoint_sha256']=sha(path.read_bytes())
    (work/f'{tag}_audit.json').write_text(json.dumps(stats,indent=2))
    print(tag,{k:v for k,v in stats.items() if k!='cases'})
    if stats['saturated'] or stats['invalid']:
        print('Warning: capped predictions or invalid geometry. Review the audit before interpretation.')


from google.colab import files
result=shutil.make_archive(str(work),'zip',root_dir=work)
with zipfile.ZipFile(result) as z:
    assert z.testzip() is None and 'stain30/weights/last.pt' in z.namelist()
print(result,sha(Path(result).read_bytes()))
files.download(result)
