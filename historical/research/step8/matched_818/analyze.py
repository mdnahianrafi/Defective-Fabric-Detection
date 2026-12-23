"""Step 8.19. Score only verified epoch-30 weights on the frozen validation data."""
from run import D,C,sha,rows,seeds,arms,plan,YOLO,config
from evaluate import TraceValidator,trace,score,save_csv,ap_per_class
import json,tempfile,sys
import numpy as np

out=D/'analysis_819'
out.mkdir(exist_ok=True)
refs={a['id']:a for a in json.loads((D/'validation.json').read_bytes())}
metric='metrics/mAP50-95(B)'
summary,details,influence=[],[],[]

def pooled(omit):
    sub=[v for k,v in trace.items() if k!=omit]
    tp=np.array([x for v in sub for x in v['tp']],bool).reshape(-1,10)
    conf=np.array([b[4] for v in sub for b in v['raw']],np.float32)
    n=sum(len(v['input_refs']) for v in sub)
    ap=ap_per_class(tp,conf,np.zeros(len(conf)),np.zeros(n))[5]
    return float(ap[0,0]),float(ap.mean())

def evaluate(seed,arm):
    name=f'{seed}_{arm}'
    folder=D/name
    epochs=rows(folder/'results.csv')
    assert [int(r['epoch']) for r in epochs]==list(range(1,31))
    logs=list(map(json.loads,(folder/'exposure.jsonl').read_text().splitlines()))
    assert logs==[dict(epoch=i,ids=ids,updates=i) for i,ids in enumerate(plan(seed,arm),1)]
    path=folder/'weights/last.pt'
    digest=sha(path)
    dest=out/(name+'.json')
    trace.clear()
    if dest.exists():
        saved=json.loads(dest.read_bytes())
        assert saved['sha']==digest
        trace.update(saved['trace'])
        ap50,ap=saved['metrics']
    else:
        model=YOLO(str(path))
        assert model.names=={0:'defect'}
        with tempfile.TemporaryDirectory() as tmp:
            val=model.val(validator=TraceValidator,data=str(config),rect=True,batch=8,
                imgsz=640,max_det=300,conf=.001,device='cpu',workers=0,plots=False,
                verbose=False,save=False,project=tmp,name='replay')
        ap50,ap=val.results_dict['metrics/mAP50(B)'],val.results_dict[metric]
    assert trace.keys()==refs.keys()
    cases=[]
    for k,r in trace.items():
        a=refs[k]
        boxes=[b['xyxy'] for b in a['boxes']]
        assert r['original']==[a['height'],a['width']]
        px,py=r['pad']
        g=r['gain']
        mapped=[[x*g+px,y*g+py,u*g+px,v*g+py] for x,y,u,v in boxes]
        assert np.allclose(mapped,r['input_refs'],atol=.001,rtol=0)
        cases.append(dict(run=name,id=k,refs=len(boxes),**score(r['native'],boxes,a['width'],a['height'],300,.25)))
    assert np.allclose(pooled(None),[ap50,ap],atol=1e-6)
    if not dest.exists():
        dest.write_text(json.dumps(dict(sha=digest,metrics=[ap50,ap],trace=trace),allow_nan=False))
    details.extend(cases)
    for k in refs:
        p,q=pooled(k)
        influence.append(dict(run=name,omit=k,AP50=p,AP=q))
    peak=max(epochs,key=lambda r:float(r[metric]))
    summary.append(dict(seed=seed,arm=arm,AP50=ap50,AP=ap,
        hits=sum(c['hits'] for c in cases),misses=sum(c['misses'] for c in cases),
        alarms=sum(c['valid']>0 for c in cases if not c['refs']),
        localized=sum(c['hits']>0 for c in cases),unmatched=sum(c['unmatched'] for c in cases),
        invalid=sum(c['invalid'] for c in cases),peak_epoch=peak['epoch'],peak=peak[metric],
        first_loss=epochs[0]['train/box_loss'],last_loss=epochs[-1]['train/box_loss'],
        live=epochs[-1][metric],seconds=epochs[-1]['time'],sha=digest))

for seed in seeds:
    for arm in arms:
        if (D/f'{seed}_{arm}'/'success').exists():
            evaluate(seed,arm)
if summary:
    save_csv(out/'summary.csv',summary)
    save_csv(out/'cases.csv',details)
    save_csv(out/'omissions.csv',influence)
if len(summary)==6:
    for field in ('AP','AP50','hits','alarms','localized','unmatched'):
        values=np.array([r[field] for r in summary]).reshape(3,2)
        print(field,values.mean(axis=0),np.diff(values).ravel())
    delta=np.diff(np.array([r['AP'] for r in influence]).reshape(3,2,28),axis=1).mean(axis=0).ravel()
    print('omit range',delta.min(),delta.max())
