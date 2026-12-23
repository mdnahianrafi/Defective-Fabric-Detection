"""Run without arguments for preflight. Use --fit SEED ARM for one fresh run."""
from scenes import D,C,sha,rows
import sys,json
sys.path.insert(0,str(C))
from train import torch,ultralytics,YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.data.utils import check_det_dataset
from pathlib import Path
if not __debug__:
    raise RuntimeError('Enable assertions')
assert ultralytics.__version__=='8.4.236'
assert sha(D/'lock.json')=='865c8a7d20a47d84e340bdc36aebd063cf25cf928b7a00bd56f26f2d21cce87a'
locked=json.loads((D/'lock.json').read_bytes())
assert all(sha(D/n)==v for n,v in locked.items())
assert sha(C/'yolo26n.pt')=='9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef'
for p in (D/'data').rglob('*'):
    if p.is_file() and p.suffix!='.cache':
        assert p.relative_to(D).as_posix() in locked
pairs=rows(D/'pairs.csv')
seeds=(20261215,20261216,20261217)
arms=('control','combined')
config=D/'data/data.yaml'
torch.set_num_threads(4)

def plan(seed,arm):
    assert seed in seeds and arm in arms
    ids=[r[arm] for r in pairs if int(r['seed'])==seed]
    assert len(ids)==1890
    return [ids[j:j+63] for j in range(0,len(ids),63)]

class Schedule:
    def __init__(self,ds,trainer):
        self.trainer=trainer
        self.index={Path(p).stem:i for i,p in enumerate(ds.im_files)}
        assert len(self.index)==len(ds)==63
        self.order=plan(trainer.args.seed,trainer.arm)
    def __len__(self):
        return 63
    def __iter__(self):
        return iter(self.index[k] for k in self.order[self.trainer.epoch])

class Paired(DetectionTrainer):
    updates=0
    def get_dataloader(self,dataset_path,batch_size=4,rank=0,mode='train'):
        if mode!='train':
            return super().get_dataloader(dataset_path,batch_size,rank,mode)
        assert batch_size==4 and rank in (-1,0)
        ds=self.build_dataset(dataset_path,mode,batch_size)
        self.sequence=Schedule(ds,self)
        self.observed=[]
        return torch.utils.data.DataLoader(ds,batch_size=4,sampler=self.sequence,
                                            num_workers=0,collate_fn=ds.collate_fn,drop_last=False)
    def preprocess_batch(self,batch):
        ids=[Path(p).stem for p in batch['im_file']]
        i=len(self.observed)
        assert ids==self.sequence.order[self.epoch][i:i+4]
        self.observed.extend(ids)
        return super().preprocess_batch(batch)
    def optimizer_step(self):
        super().optimizer_step()
        self.updates+=1

def log_epoch(t):
    assert t.observed==t.sequence.order[t.epoch] and t.updates==t.epoch+1
    with (t.save_dir/'exposure.jsonl').open('a') as f:
        print(json.dumps(dict(epoch=t.epoch+1,ids=t.observed,updates=t.updates)),file=f)
    t.observed.clear()

def fit(seed,arm):
    plan(seed,arm)
    Paired.arm=arm
    name=f'{seed}_{arm}'
    assert not (D/name).exists(),'Existing run preserved'
    model=YOLO(str(C/'yolo26n.pt'))
    model.add_callback('on_train_epoch_end',log_epoch)
    model.train(trainer=Paired,data=str(config),project=str(D),name=name,device='cpu',
        epochs=30,patience=100,imgsz=640,batch=4,nbs=64,workers=0,seed=seed,deterministic=True,
        optimizer='AdamW',lr0=.001,weight_decay=.0005,warmup_epochs=0,
        amp=False,cache=False,save=True,val=True,plots=False,rect=False,close_mosaic=0,
        mosaic=0,mixup=0,copy_paste=0,fliplr=0,flipud=0,scale=0,translate=0,
        hsv_h=0,hsv_s=0,hsv_v=0)
    assert model.trainer.updates==30 and (D/name/'weights/last.pt').exists()

def check():
    from types import SimpleNamespace
    from ultralytics.data import YOLODataset
    meta=check_det_dataset(str(config))
    train=YOLODataset(img_path=meta['train'],data=meta,augment=False,imgsz=640)
    val=YOLODataset(img_path=meta['val'],data=meta,augment=False,imgsz=640)
    assert len(val)==28 and sum(len(x['cls']) for x in val.labels)==20
    for seed in seeds:
        for arm in arms:
            t=SimpleNamespace(args=SimpleNamespace(seed=seed),arm=arm)
            sampler=Schedule(train,t)
            loader=torch.utils.data.DataLoader(train,batch_size=4,sampler=sampler,collate_fn=train.collate_fn)
            assert len(loader)==16
            total=0
            for t.epoch in range(30):
                batches=list(loader.batch_sampler)
                assert [len(b) for b in batches]==[4]*15+[3]
                ids=[i for b in batches for i in b]
                assert [Path(train.im_files[i]).stem for i in ids]==sampler.order[t.epoch]
                counts=[len(train.labels[i]['cls']) for i in ids]
                assert counts.count(0)==13
                total+=sum(counts)
            assert total==(2300 if arm=='control' else 1740)
            assert [Path(p).stem for p in next(iter(loader))['im_file']]==sampler.order[29][:4]
            print(seed,arm,total,'PASS')
if __name__=='__main__':
    if len(sys.argv)==1:
        check()
    else:
        assert len(sys.argv)==4 and sys.argv[1]=='--fit'
        fit(int(sys.argv[2]),sys.argv[3])
