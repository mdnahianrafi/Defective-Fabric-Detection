"""Build the self-contained Colab instructions and execute the archive checks locally."""
from pathlib import Path
import json,ast,tempfile
D=Path(__file__).resolve().parent
verify="""from pathlib import Path
import csv, io, json, hashlib, zipfile
from PIL import Image
from collections import Counter

root = Path('/content')
archive = root/'pathirana_pilot_02.zip'
dataset = root/'pathirana_pilot_02'
expected = '736e1b03c69bfc1b44a52574472d7c22ac4aea3ca7c7063cbd3b663bd7c1c949'
def sha(data):
    return hashlib.sha256(data).hexdigest()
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
"""
setup="""import torch, sys, subprocess
assert torch.cuda.is_available(), 'Connect a GPU runtime, then upload the ZIP to that runtime.'
print(torch.cuda.get_device_name(0), torch.__version__)
subprocess.check_call([sys.executable,'-m','pip','install','-q','ultralytics==8.4.236'])
import ultralytics
from ultralytics import YOLO
assert ultralytics.__version__=='8.4.236'
"""
train="""import time, platform, shutil
from datetime import datetime, timezone
import numpy as np
work=root/('Pilot_02_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
work.mkdir()
shutil.copy2(dataset/'manifest.csv',work/'manifest.csv')
shutil.copy2(dataset/'data.yaml',work/'data.yaml')
start=time.monotonic()
torch.cuda.reset_peak_memory_stats()
model=YOLO('yolo26n.pt')
weights=Path(model.ckpt_path)
meta=dict(dataset_sha256=expected,python=platform.python_version(),torch=torch.__version__,
          gpu=torch.cuda.get_device_name(0),ultralytics=ultralytics.__version__,initial_sha256=sha(weights.read_bytes()))
model.train(data=str(dataset/'data.yaml'),project=str(work),name='smoke',device=0,
            epochs=1,imgsz=640,batch=4,workers=0,seed=20261213,deterministic=True,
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
"""
test="""check=YOLO(str(ckpt))
assert check.names=={0:'visible_stain'}, check.names
photos=sorted((dataset/'images/val').glob('*.jpg'))
assert len(photos)==7
predictions={}
for p in photos:
    r=check.predict(source=str(p),imgsz=640,rect=False,device=0,conf=0.001,max_det=100,verbose=False)[0]
    h,w=r.orig_shape
    boxes=r.boxes.data.cpu().tolist()
    for x,y,u,v,s,c in boxes:
        assert 0<=x<=u<=w and 0<=y<=v<=h and 0<=s<=1 and c==0
    predictions[p.stem]=boxes
    print(p.stem,len(boxes),'candidates',boxes[:1])
dest=work/'validation_predictions.json'
dest.write_text(json.dumps(predictions,allow_nan=False))
assert json.loads(dest.read_text())==predictions
print('PASS — checkpoint reloaded and predictions verified. The 0.001 floor is diagnostic only.')
"""
export="""from google.colab import files
result=shutil.make_archive(str(work),'zip',root_dir=work)
with zipfile.ZipFile(result) as z:
    assert z.testzip() is None and 'smoke/weights/last.pt' in z.namelist()
print(result,sha(Path(result).read_bytes()))
files.download(result)
"""
cells=[]
def add(source,code=False):
    cell=dict(cell_type='code' if code else 'markdown',metadata={},source=source.splitlines(True))
    if code:
        ast.parse(source)
        cell.update(outputs=[],execution_count=None)
    cells.append(cell)
add('# Pilot 02 · Visible stains only\nDevelopment check on Pathirana. Connect a T4 before uploading **pathirana_pilot_02.zip** to the Colab Files panel. Wait for the upload to finish. Run one cell at a time. Avoid Run all. Runtime files are temporary.')
add(verify,True)
add('## Check the GPU and install the pilot version\nUse a fresh runtime. If Colab requests a session restart after installation, rerun both setup cells.')
add(setup,True)
add('## One-epoch smoke test\nRun this cell when ready to train. This checks the pipeline. The validation sample is too small to establish performance. Use the last checkpoint for this single epoch.')
add(train,True)
add('## Reload and record validation predictions\nEach candidate has x1, y1, x2, y2, score and class ID. No final alarm threshold is selected.')
add(test,True)
add('## Download the run before disconnecting\nKeep the ZIP in Downloads for analysis. If prediction checks fail, this cell can still export the completed training run.')
add(export,True)
with tempfile.TemporaryDirectory() as t:
    import shutil
    shutil.copyfile(D/'pathirana_pilot_02.zip',Path(t)/'pathirana_pilot_02.zip')
    exec(verify.replace("Path('/content')",'Path('+repr(t)+')'),{})
nb=dict(nbformat=4,nbformat_minor=4,metadata={'accelerator':'GPU','kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},cells=cells)
(D/'Pilot_02_Stain.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf8')
