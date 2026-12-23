from pathlib import Path
import json,sys,shutil,tempfile,zipfile,platform,os
from storage import digest,latest,commit
import torch,ultralytics
from ultralytics import YOLO
assert __debug__ and torch.cuda.is_available(), 'Connect a GPU runtime, then rerun.'
assert ultralytics.__version__=='8.4.236'
root=Path('/content/drive/MyDrive/Fabric_821I')
archive=root/'Fabric_CV_821I.zip'
expected='14fa41185b8ec0ca7eb734caa567bde4ba59910b0fadaaf859c35df6777fdc7c'
initial='9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef'
assert digest(archive)==expected,'Check Drive upload and file name'
local=Path('/content/fabric_821i')
local.mkdir(exist_ok=True)
os.chdir(local)
with zipfile.ZipFile(archive) as z:z.extractall(local)
sys.path.insert(0,str(local))
from prepare import prepare,names
settings=dict(epochs=100,patience=0,imgsz=640,batch=4,workers=0,seed=20261213,deterministic=True,
              optimizer='AdamW',lr0=.001,weight_decay=.0005,warmup_epochs=0,amp=False,cache=False,
              save=True,val=False,plots=False,rect=False,mosaic=0,mixup=0,copy_paste=0,
              fliplr=0,flipud=0,scale=0,translate=0,hsv_h=0,hsv_s=0,hsv_v=0)
def run(plan):
    tag=plan['id']
    folder=root/'yolo_100_v1'/tag
    folder.mkdir(exist_ok=True,parents=True)
    config=dict(run=plan,data=expected,weights=initial,settings=settings,ultralytics=ultralytics.__version__)
    epoch,pt=latest(folder,config)
    if epoch==settings['epochs']:
        print(tag,'already completed',pt)
        return
    fold=plan['fold']
    dest=local/f'fold_{fold}'
    if dest.exists():
        # Replace only the disposable local data cache, never any Drive files.
        dest.rename(Path(tempfile.mkdtemp(dir=local))/'prior')
    dest=prepare(fold)
    project=local/'runs'
    out=project/tag
    out.mkdir(parents=True,exist_ok=True)
    data=str(dest/'data.yaml')
    if pt:
        print(tag,'resuming at epoch',epoch+1)
        weights=local/'resume.pt'
        shutil.copyfile(pt,weights)
        shutil.copyfile(pt.with_suffix('.csv'),out/'results.csv')
        assert digest(weights)==digest(pt)
    else:
        print(tag,'starting from pretrained weights')
        weights=local/'yolo26n.pt'
        if not weights.exists() or digest(weights)!=initial:
            torch.hub.download_url_to_file('https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt',str(weights),hash_prefix=initial)
        assert digest(weights)==initial
    model=YOLO(str(weights))
    if pt:
        assert model.ckpt['epoch']+1==epoch and model.ckpt['optimizer'] is not None
    def started(t):
        assert t.start_epoch==epoch and t.epochs==settings['epochs']
        assert Path(t.save_dir).resolve()==out.resolve() and Path(t.args.data).resolve()==Path(data)
        assert list(t.data['names'].values())==names and len(t.train_loader.dataset)==142
        assert t.data['train']==t.data['val']
        log=dict(start=epoch+1,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),python=platform.python_version(),args=vars(t.args))
        (folder/f'start_{epoch+1:04d}.json').write_text(json.dumps(log,default=str,indent=2))
    def saved(t):
        e=t.epoch+1
        state=torch.load(t.last,map_location='cpu',weights_only=False)
        assert state['epoch']==e-1 and state['optimizer'] is not None and state['ema'] is not None
        commit(folder,config,e,Path(t.last),Path(t.csv))
        print(tag,'Drive verified epoch',e,flush=True)
    model.add_callback('on_train_start',started)
    model.add_callback('on_model_save',saved)
    if pt:model.train(resume=True,device=0,data=data)
    else:model.train(project=str(project),name=tag,exist_ok=True,data=data,device=0,**settings)
    assert latest(folder,config)[0]==settings['epochs']
for plan in json.loads((local/'runs.json').read_text()):
    if plan['model']=='yolo26n':run(plan)
print('Three terminal checkpoints saved. Held images remain unscored.')
