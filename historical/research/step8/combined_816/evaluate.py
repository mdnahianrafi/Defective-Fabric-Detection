"""Replay the fixed endpoint and earliest peak, with the same batch geometry as validation."""
import csv
import json
import math
import tempfile
from pathlib import Path
from train import D, YOLO, sha, torch, ultralytics
import numpy as np
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import ap_per_class

run=D/'run'
out=D/'analysis'
data=D/'dataset'
trace={}

def read_csv(p):
    with p.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def save_csv(p,records):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

class TraceValidator(DetectionValidator):
    def update_metrics(self,preds,batch):
        for pred,target in zip(preds,self._prepare_batch(batch),strict=True):
            key=Path(target['im_file']).stem
            assert key not in trace
            raw=torch.cat([pred['bboxes'],pred['conf'][:,None],pred['cls'][:,None]],1)
            native=raw.clone()
            native[:,:4]=self.scale_preds(pred,target)['bboxes']
            (gx,gy),(px,py)=target['ratio_pad']
            assert abs(gx-gy)<1e-6
            h,w=target['ori_shape']
            xy=(raw[:,:4]-raw.new_tensor([px,py,px,py]))/gx
            xy[:,0::2].clamp_(0,w)
            xy[:,1::2].clamp_(0,h)
            assert torch.allclose(xy,native[:,:4],atol=.001,rtol=0)
            correct=self._process_batch(pred,target)['tp']
            trace[key]=dict(shape=list(batch['img'].shape[2:]),original=[h,w],
                gain=gx,pad=[px,py],input_refs=target['bboxes'].tolist(),
                raw=raw.tolist(),native=native.tolist(),tp=correct.tolist())
        super().update_metrics(preds,batch)

def iou(a,b):
    x,y,u,v=a[:4]
    l,t,r,d=b
    inter=max(0,min(u,r)-max(x,l))*max(0,min(v,d)-max(y,t))
    return inter/((u-x)*(v-y)+(r-l)*(d-t)-inter)

def score(boxes,refs,w,h,limit,cutoff):
    remaining=set(range(len(refs)))
    hits=[]
    invalid=[]
    valid=[]
    for rank,b in enumerate(boxes[:limit],1):
        x,y,u,v,s,c=b
        assert all(map(math.isfinite,b)) and c==0 and 0<=s<=1
        if s<cutoff:
            continue
        if not (0<=x<u<=w and 0<=y<v<=h):
            invalid.append(rank)
            continue
        valid.append((rank,b))
    for rank,b in sorted(valid,key=lambda t:-t[1][4]):
        if remaining:
            j=max(sorted(remaining),key=lambda j:iou(b,refs[j]))
            overlap=iou(b,refs[j])
            if overlap>=.5:
                remaining.remove(j)
                hits.append([rank,j+1,b[4],overlap])
    return dict(valid=len(valid),invalid=len(invalid),hits=len(hits),misses=len(remaining),
                unmatched=len(valid)-len(hits),matches=hits,
                top_valid_score=max((b[4] for _,b in valid),default=None),
                best_iou=[max((iou(b,t) for _,b in valid),default=0) for t in refs])

def summarize(tag,source,stats,limit,cutoff):
    group=[r for r in stats if r['source']==source or source=='All']
    def total(key):
        return sum(r[key] for r in group)
    hits=total('hits')
    n=total('valid')
    return dict(checkpoint=tag,source=source,limit=limit,cutoff=cutoff,photos=len(group),
        valid=n,invalid=total('invalid'),hits=hits,misses=total('misses'),unmatched=total('unmatched'),
        precision=hits/n if n else None,recall=hits/total('refs'),
        positive_photos=sum(r['refs']>0 for r in group),localized=sum(r['hits']>0 for r in group),
        positive_alarms=sum(r['valid']>0 and r['refs']>0 for r in group),
        negatives=sum(r['refs']==0 for r in group),
        negative_alarms=sum(r['valid']>0 and not r['refs'] for r in group))

def replay():
    if not __debug__:
        raise RuntimeError('Use assertions')
    env=json.loads((run/'environment.json').read_text())
    assert env['epoch']==30 and env['ultralytics']==ultralytics.__version__
    assert env['input_sha256']==sha(D/'combined_816.zip')
    assert sha(data/'manifest.csv')==sha(D/'manifest.csv')
    manifest={r['case']:r for r in read_csv(data/'manifest.csv') if r['split']=='val'}
    assert len(manifest)==8
    for path,checksum in json.loads((data/'checksums.json').read_text()).items():
        assert sha(data/path)==checksum
    epochs=read_csv(run/'results.csv')
    assert [int(r['epoch']) for r in epochs]==list(range(1,31))
    best=max(epochs,key=lambda r:float(r['metrics/mAP50-95(B)']))
    assert int(best['epoch'])==env['peak_epoch']
    torch.set_num_threads(4)
    out.mkdir(exist_ok=True)
    summary,details,aprows=[],[],[]
    for tag,row in [('last',epochs[-1]),('earliest',best)]:
        weights=run/'weights'/f'{tag}.pt'
        assert sha(weights)==env['weights'][weights.name]
        model=YOLO(str(weights))
        assert model.names=={0:'defect'}
        trace.clear()
        with tempfile.TemporaryDirectory() as tmp:
            val=model.val(validator=TraceValidator,data=str(data/'data.yaml'),rect=True,batch=8,
                imgsz=640,max_det=300,conf=.001,device='cpu',workers=0,plots=False,
                verbose=False,save=False,project=tmp,name='replay')
        assert trace.keys()==manifest.keys()
        for k,r in trace.items():
            m=manifest[k]
            assert r['original']==[int(m['height']),int(m['width'])]
            px,py=r['pad']
            g=r['gain']
            targets=[[x*g+px,y*g+py,u*g+px,v*g+py] for x,y,u,v in json.loads(m['xyxy'])]
            assert np.allclose(targets,r['input_refs'],atol=.001,rtol=0)
        (out/f'{tag}.json').write_text(json.dumps(trace,allow_nan=False))
        for source in ['All','Islam','Pathirana']:
            subset=[r for k,r in trace.items() if source=='All' or manifest[k]['source']==source]
            tp=np.array([t for r in subset for t in r['tp']],dtype=bool).reshape(-1,10)
            scores=np.array([b[4] for r in subset for b in r['raw']],dtype=np.float32)
            refs=sum(len(r['input_refs']) for r in subset)
            ap=ap_per_class(tp,scores,np.zeros(len(scores)),np.zeros(refs))[5]
            ap50,mean=float(ap[0,0]),float(ap.mean())
            if source=='All':
                ap50=val.results_dict['metrics/mAP50(B)']
                mean=val.results_dict['metrics/mAP50-95(B)']
            aprows.append(dict(checkpoint=tag,epoch=row['epoch'],source=source,refs=refs,
                AP50=ap50,AP50_95=mean,raw_hits=int(tp[:,0].sum()),
                raw_predictions=len(scores),capped=sum(len(r['raw'])==300 for r in subset)))
        for limit,cutoff in [(1,.001),(10,.001),(100,.001),(300,.001),(300,.25)]:
            group=[]
            for k,r in trace.items():
                m=manifest[k]
                h,w=r['original']
                group.append(dict(checkpoint=tag,case=k,source=m['source'],target=m['target'],
                    limit=limit,cutoff=cutoff,refs=int(m['boxes']),
                    **score(r['native'],json.loads(m['xyxy']),w,h,limit,cutoff)))
            details.extend(group)
            for source in ['All','Islam','Pathirana']:
                summary.append(summarize(tag,source,group,limit,cutoff))
    save_csv(out/'localization.csv',summary)
    save_csv(out/'cases.csv',details)
    save_csv(out/'validation_ap.csv',aprows)
    print(aprows)
if __name__=='__main__':
    replay()
