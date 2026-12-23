"""Descriptive summaries. Never stack photos across seeds."""
import json,hashlib
from statistics import mean

def paired(folder,model,schedule):
    pairs=[]
    for seed in ('20261213','20261214','20261215'):
        runs={}
        for row in schedule:
            if row['seed']!=seed or row['model']!=model:
                continue
            d=folder/row['run_id']
            mark=json.loads((d/'complete.json').read_text())
            raw=(d/'metrics.json').read_bytes()
            if mark['run']!=row['run_id'] or mark['inputs']!=folder.name or hashlib.sha256(raw).hexdigest()!=mark['hashes']['metrics.json']:
                raise ValueError('Mismatched run')
            runs[row['arm']]=json.loads(raw)
        a,b=runs['baseline'],runs['diverse']
        for key in ('0.25','validation'):
            if key not in a['points'] or key not in b['points']:
                pairs.append(dict(seed=seed,point=key,unavailable=True))
                continue
            x,y=a['points'][key],b['points'][key]
            xa,ya=({r['case'] for r in p['photos'] if not r['actual'] and r['defective']} for p in (x,y))
            delta=y['localized']['count']-x['localized']['count']
            pairs.append(dict(seed=seed,point=key,thresholds=[x['threshold'],y['threshold']],
                              baseline_fp=x['FP'],diverse_fp=y['FP'],delta_far=(y['FP']-x['FP'])/18,
                              fixed=sorted(xa-ya),new=sorted(ya-xa),delta_localized=delta/10,
                              loss_flag=delta<0,delta_auroc=b['auroc']-a['auroc'],
                              **{k+'_delta_far':(y['liu'][k]['rate']['count']-x['liu'][k]['rate']['count'])/11
                                 for k in ('lattice','printed')}))
    main=[p for p in pairs if p['point']=='0.25']
    stats={}
    for k in ['delta_far','delta_localized','delta_auroc','printed_delta_far','lattice_delta_far']:
        v=[p[k] for p in main]
        stats[k]=dict(mean=mean(v),minimum=min(v),maximum=max(v))
    return dict(detector=model,paired=pairs,descriptive_at_025=stats)
