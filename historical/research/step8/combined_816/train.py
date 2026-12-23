"""30 epochs from original pretrained weights. Terminal epoch primary, earliest AP peak secondary."""
import hashlib, json, os, platform, shutil, sys, time, zipfile
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D/'.deps'),str(D.parent/'extended_30/.runtime')]
os.environ.update(YOLO_CONFIG_DIR=str(D/'.deps'),YOLO_OFFLINE='true',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
import torch, polars, ultralytics
from ultralytics import YOLO
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def train():
    if not __debug__:
        raise RuntimeError('Enable checks')
    archive=D/'combined_816.zip'
    weights=D/'yolo26n.pt'
    assert sha(archive)=='69e34a67fbb24de59e77d80cc6afb17879225ffb78a26c420114db4babec1063'
    assert sha(weights)=='9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef'
    assert ultralytics.__version__=='8.4.236'
    data=D/'dataset'
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        if not data.exists():
            z.extractall(data)
        sums=json.loads(z.read('checksums.json'))
        assert all(sha(data/n)==h for n,h in sums.items())
        assert {p.relative_to(data).as_posix() for p in data.rglob('*') if p.is_file() and p.suffix!='.cache'}==set(z.namelist())
    run=D/'run'
    if (run/'results.csv').exists():
        raise RuntimeError('Existing run preserved')
    torch.set_num_threads(4)
    device=0 if torch.cuda.is_available() else 'cpu'
    info=dict(input_sha256=sha(archive),initial_sha256=sha(weights),torch=torch.__version__,
              ultralytics=ultralytics.__version__,python=platform.python_version(),polars=polars.__version__,
              device=torch.cuda.get_device_name(0) if device==0 else 'cpu')
    model=YOLO(str(weights))
    start=time.monotonic()
    best=-1.
    def checkpoint(t):
        nonlocal best
        ap=float(t.metrics['metrics/mAP50-95(B)'])
        if ap>best:
            best=ap
            info.update(peak_epoch=t.epoch+1,peak_ap=best)
            shutil.copyfile(t.last,run/'weights/earliest.pt')
        info.update(epoch=t.epoch+1,elapsed=time.monotonic()-start)
        (run/'progress.json').write_text(json.dumps(info,indent=2))
    model.add_callback('on_model_save',checkpoint)
    model.train(data=str(data/'data.yaml'),project=str(D),name='run',exist_ok=True,device=device,
                epochs=30,patience=100,imgsz=640,batch=4,workers=0,seed=20261213,deterministic=True,
                optimizer='AdamW',lr0=.001,weight_decay=.0005,warmup_epochs=0,
                amp=False,cache=False,save=True,val=True,plots=False,rect=False,
                mosaic=0,mixup=0,copy_paste=0,fliplr=0,flipud=0,scale=0,translate=0,
                hsv_h=0,hsv_s=0,hsv_v=0)
    assert info['epoch']==30 and model.names=={0:'defect'}
    info.update(seconds=time.monotonic()-start,weights={p.name:sha(p) for p in (run/'weights').glob('*.pt')})
    (run/'environment.json').write_text(json.dumps(info,indent=2))
    print('Completed',info)
if __name__=='__main__':
    train()
