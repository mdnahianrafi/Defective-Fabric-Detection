"""Check archived evidence, inverse transforms and paired cap comparisons."""
import csv
import json
from zipfile import ZipFile
from audit_return import ROOT, ARCHIVE
from metrics import assess, overlap

out = ROOT/'trace_810'
rows = list(csv.DictReader((ROOT.parent/'pilot_02/manifest.csv').read_text().splitlines()))
refs = {r['case']:json.loads(r['xyxy']) for r in rows if r['split']=='val'}
with ZipFile(ARCHIVE) as z:
    saved = json.loads(z.read('last_predictions.json'))
    last = list(csv.DictReader(z.read('stain30/results.csv').decode().splitlines()))[-1]
recorded = json.loads((out/'validation_metrics.json').read_text())
for name, value in recorded.items():
    if name.startswith('metrics/'):
        assert abs(value-float(last[name])) < .000005
export = json.loads((out/'export.json').read_text())
for k,boxes in saved.items():
    replay = export[k]['native']
    def distance(a,b):
        return max(abs(x-y) for x,y in zip(a[:4],b[:4]))
    order = [min(range(len(replay)),key=lambda j:distance(a,replay[j])) for a in boxes]
    assert sorted(order)==list(range(len(boxes)))
    print(k, 'rank shifts', [(i+1,j+1) for i,j in enumerate(order) if i!=j],
          'max aligned px',max(distance(a,replay[j]) for a,j in zip(boxes,order)))
summary = []
for mode in ('export','square300','validation'):
    data = json.loads((out/f'{mode}.json').read_text())
    assert set(data)==set(refs)
    for case,d in data.items():
        if mode=='square300':
            assert export[case]['native']==d['native'][:100]
        if mode=='export':
            assert len(saved[case])==len(d['native'])==100
        h,w=d['original']
        px,py=d['pad']
        gain=d['gain']
        targets=[[x*gain+px,y*gain+py,u*gain+px,v*gain+py] for x,y,u,v in refs[case]]
        if mode=='validation':
            assert len(targets)==len(d['input_refs'])
            assert all(abs(i-j)<.001 for a,b in zip(targets,d['input_refs']) for i,j in zip(a,b))
        assert d['error'] < .01
    for limit in ([100] if mode=='export' else [100,300]):
        stats = assess({k:d['native'][:limit] for k,d in data.items()},rows)
        for k,d in data.items():
            s=stats['cases'][k]
            h,w=d['original']
            xpad,ypad=d['pad']
            gain=d['gain']
            outside=[]
            for rank,(x,y,u,v,score,cls) in enumerate(d['raw'][:limit],1):
                assert x<u and y<v
                if u<=xpad or v<=ypad or x>=xpad+gain*w or y>=ypad+gain*h:
                    outside.append(rank)
            assert outside==s['invalid_ranks']
            hits=[a[0] for a in s['hits']]
            if mode=='validation':
                assert hits==[i for i in d['trainer_hits'] if i<=limit]
            summary.append(dict(mode=mode,limit=limit,case=k,canvas=d['shape'][0],
                left=xpad,top=ypad,gain=gain,saved=s['saved'],outside=len(outside),
                inverse_error_px=d['error'],hits=s['hits'],
                unclipped_iou=[overlap(d['projected'][i-1],refs[k][j-1]) for i,j,*_ in s['hits']],
                valid_025=sum(b[4]>=.25 for i,b in enumerate(d['native'][:limit],1) if i not in outside)))
        print(mode,limit,stats['invalid'],[(k,s['hits']) for k,s in stats['cases'].items() if s['hits']])
with (out/'cases.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=summary[0])
    writer.writeheader()
    writer.writerows(summary)
print('max error',max(t['inverse_error_px'] for t in summary),'valid >=.25',sum(t['valid_025'] for t in summary))
print('same-rank max delta', [max(abs(a[i]-b[i]) for k in saved for a,b in zip(saved[k],export[k]['native'])) for i in range(5)])
print('pre-clip hits',[(t['mode'],t['case'],t['unclipped_iou']) for t in summary if t['hits']])
