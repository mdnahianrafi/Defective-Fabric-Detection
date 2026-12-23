from pathlib import Path
import json,sys,shutil,tempfile,zipfile,platform,os
from storage import digest,latest,commit
import torch,ultralytics
from ultralytics import YOLO
assert __debug__ and torch.cuda.is_available(), 'Connect a GPU runtime, then rerun.'
assert ultralytics.__version__=='8.4.236'
root=Path('/content/drive/MyDrive/Fabric_821J')
archive=root/'Fabric_Detection_821J.zip'
expected='b3d186f17a3c473c09ee6aacc31f3a4d42244b7c83d494deb790d1dd19c5da7f'
initial='9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef'
assert digest(archive)==expected,'Check Drive upload and file name'
local=Path('/content/fabric_821j')
local.mkdir(exist_ok=True)
# Each extraction uses a private run directory. Keep the training path stable across restarts.
cache=local/'dataset'
if cache.exists():
    assert cache.is_dir() and not cache.is_symlink() and (cache/'.our_cache').is_file()
    cache.rename(Path(tempfile.mkdtemp(dir=local))/'previous')
cache.mkdir()
(cache/'.our_cache').touch()
local=cache
os.chdir(local)
with zipfile.ZipFile(archive) as z:z.extractall(local)
sys.path.insert(0,str(local))
from prepare import prepare,names,plans
from metrics import evaluate,score,csv
import gc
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
    fold=plan['fold']
    dest=local/f'fold_{fold}'
    dest=prepare(fold)
    if epoch==settings['epochs']:
        print(tag,'completed, skipping training')
        return evaluate(YOLO(str(pt)),local,fold,folder,names)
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
        assert list(t.data['names'].values())==names and len(t.train_loader.dataset)==plans[fold]['train']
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
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return evaluate(YOLO(str(latest(folder,config)[1])),local,fold,folder,names)
mode=sys.argv[1]
assert mode in ('full','cv')
combined={}
all_rows=[]
for fold in (['full'] if mode=='full' else ['1','2','3']):
    predictions=run(dict(id=f'yolo26n_f{fold}_s20261213',model='yolo26n',fold=fold,seed=20261213))
    assert not combined.keys() & predictions.keys()
    combined.update(predictions)
    with (local/f'fold_{fold}_held.csv').open() as f:all_rows.extend(csv.DictReader(f))
    gc.collect()
    torch.cuda.empty_cache()
report=score(all_rows,combined,names)
report['mode']=mode
report['by_source']={}
for src in sorted({r['source'] for r in all_rows}):
    sub=[r for r in all_rows if r['source']==src]
    report['by_source'][src]=score(sub,{r['case']:combined[r['case']] for r in sub},names)
out=root/'yolo_100_v1'/f'{mode}_metrics.json'
out.write_text(json.dumps(report,indent=2))
print('Saved',out)
print(json.dumps(report,indent=2))
