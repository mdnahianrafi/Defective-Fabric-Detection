"""Paired photo bootstrap and post hoc balanced-accuracy cutoff, no inference."""
from pathlib import Path
import csv
import numpy as np

root = Path(__file__).resolve().parents[1]/'evidence/study3'
with (root/'photos.csv').open() as f:
    rows = list(csv.DictReader(f))
with (root/'metrics.csv').open() as f:
    original = {(r['model'],r['arm']):float(r['AUROC']) for r in csv.DictReader(f)
                if r['point']=='0.25' and r['seed']=='20261213'}
rng = np.random.default_rng(20261213)
pos = rng.integers(10,size=(10000,10))
neg = rng.integers(18,size=(10000,18))
keys = {}
out = []
for model in ['YOLO26n','FasterRCNN_ResNet50_FPN_v2','RF_DETR_Nano']:
    for arm in ('baseline','diverse'):
        run = model+'_20261213_'+arm
        def scores(split,target,n):
            data = sorted((r['case'],float(r['score'])) for r in rows
                          if r['run']==run and r['split']==split and r['target']==target)
            ids, values = zip(*data)
            assert len(set(ids))==len(ids)==n and keys.setdefault((split,target),ids)==ids
            return np.array(values)
        p = scores('panel','visible_stain',10)
        q = scores('panel','background',18)
        a = scores('cal','visible_stain',20)
        b = scores('cal','background',10)
        # Twice the number of correct negatives plus correct positives is 40 x BA.
        t = max(np.unique(np.r_[a,b,1.0]),key=lambda x: ((a>=x).sum()+2*(b<x).sum(),x))
        wins = (p[:,None]>q).astype(float)+.5*(p[:,None]==q)
        auc = wins.mean()
        assert np.isclose(auc,original[model,arm])
        sims = wins[pos[:,:,None],neg[:,None,:]].mean(axis=(1,2))
        record = [model,arm,auc,*np.quantile(sims,[.025,.975]),t,(p>=t).sum(),(q>=t).sum()]
        if arm=='baseline':
            base,prev = auc,sims
            record.extend(['']*3)
        else:
            record.extend([auc-base,*np.quantile(sims-prev,[.025,.975])])
        out.append(record)
        print(model,arm,*[round(float(v),4) for v in record[2:] if v!=''])
with (root/'sensitivity.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow('model arm auc lo hi ba_cutoff TP FP delta lo_delta hi_delta'.split())
    w.writerows(out)
