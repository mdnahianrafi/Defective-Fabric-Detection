"""Rebuild the offline report with Python 3.11+ and Pillow."""
import base64
import csv
import hashlib
import io
import json
import statistics
import zipfile
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / 'results_821n'
DATA = ROOT.parent / 'reconciliation_821m/Fabric_Detection_821M.zip'


def iou(a,b):
    def area(r):
        return (r[2]-r[0])*(r[3]-r[1])
    dx,dy = [max(0,min(a[k+2],b[k+2])-max(a[k],b[k])) for k in (0,1)]
    return dx*dy/(area(a)+area(b)-dx*dy)


def analyze(row, outputs):
    key = row['case']
    w,h = int(row['width']),int(row['height'])
    truth = json.loads(row['xyxy'])
    preds = sorted((p for p in outputs if p['score']>=.25),key=lambda p:-p['score'])
    pairs = {}
    records = []
    for j,p in enumerate(preds,1):
        scores = [(iou(p['xyxy'],t),i) for i,t in enumerate(truth,1)]
        score,i = max((s for s in scores if s[1] not in pairs),default=(0,None))
        if score>=.5:
            pairs[i] = (j,score)
        records.append(dict(case=key,id=f'P{j}',label=p['type'],box=p['xyxy'],confidence=p['score'],
                            partner=f'G{i}' if score>=.5 else '',match_iou=score if score>=.5 else None,
                            best_iou=max(scores,default=(0,None))[0] if truth else None))
    labels = []
    for i,t in enumerate(truth,1):
        j,score = pairs.get(i,(None,None))
        scale = 640/max(w,h)
        width,height = (t[2]-t[0])*scale,(t[3]-t[1])*scale
        size = (width*height)**.5
        best = max((iou(t,p['xyxy']) for p in preds),default=0)
        labels.append(dict(case=key,id=f'G{i}',label=row['target'],box=t,confidence=None,
                           partner=f'P{j}' if j else '',match_iou=score,best_iou=best,
                           width640=width,height640=height,size640=size,
                           band=0 if size<32 else 1 if size<96 else 2,
                           outcome='Matched' if j else 'No prediction' if not preds else
                           'No overlap' if not best else 'Below IoU' if best<.5 else 'Competing match'))
    status = ('Missed' if not preds else 'No match' if not pairs else
              'Partial' if len(pairs)<len(truth) else 'All located') if truth else (
              'False alarm' if preds else 'Clean')
    return dict(case=key,path=row['path'],w=w,h=h,status=status,gt=labels,pred=records,hits=len(pairs))


def export(name, rows):
    with (ROOT/name).open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build():
    with zipfile.ZipFile(RUN/'Experiment_A_50_epochs_results.zip') as z:
        preds = json.loads(z.read('predictions.json'))
        marker = json.loads(z.read('epoch_0050.json'))
        assert marker['epoch']==50 and json.loads(z.read('development_metrics.json'))['invalid_predictions_excluded']==0
    with DATA.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==marker['config']['data']
    with (RUN/'cases.csv').open() as f:
        reference = {r['case']:r for r in csv.DictReader(f)}
    cases = []
    with zipfile.ZipFile(DATA) as z:
        rows = csv.DictReader(io.StringIO(z.read('fold_full_held.csv').decode('utf-8-sig')))
        for row in rows:
            key = row['case']
            c = analyze(row,preds[key])
            assert [len(c['gt']),len(c['pred']),c['hits']]==[int(reference[key][k]) for k in ('actual','predicted','matched')]
            raw = z.read('pool/'+key+'.jpg')
            assert hashlib.sha256(raw).hexdigest()==row['sha256']
            with Image.open(io.BytesIO(raw)) as im:
                assert im.size==(c['w'],c['h']) and im.getexif().get(274,1)==1
                im.verify()
            c['photo'] = base64.b64encode(raw).decode()
            cases.append(c)
    assert len(cases)==39 and {c['case'] for c in cases}==set(preds)==set(reference)
    gt = [g for c in cases for g in c['gt']]
    out = [p for c in cases for p in c['pred']]
    assert (len(gt),len(out),sum(c['hits'] for c in cases))==(76,49,39)
    export('annotations.csv',gt)
    export('predictions.csv',out)
    bands = []
    for i,name in enumerate(['Under 32 px','32 to under 96 px','96 px or more']):
        group = [g for g in gt if g['band']==i]
        hits = sum(bool(g['partner']) for g in group)
        bands.append(dict(size=name,photos=len({g['case'] for g in group}),matched=hits,total=len(group),
                          recall=round(100*hits/len(group),1) if group else None))
    export('size.csv',bands)
    from collections import Counter
    print(bands,Counter(g['outcome'] for g in gt))
    for flag in (True,False):
        print(flag,statistics.median(g['size640'] for g in gt if bool(g['partner'])==flag),
              statistics.median(p['confidence'] for p in out if bool(p['partner'])==flag))
    print([(p['case'],round(p['confidence'],3),p['best_iou']) for p in out if not p['partner']])
    template = (ROOT/'template.html').read_text(encoding='utf-8-sig')
    (ROOT/'Review.html').write_text(template.replace('__DATA__',json.dumps([cases,bands])),encoding='utf8')


if __name__=='__main__':
    build()
