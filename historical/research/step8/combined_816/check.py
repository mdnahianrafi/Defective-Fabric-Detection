"""Check recorded outputs and predictions against earlier independent scoring code."""
import csv
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

D=Path(__file__).resolve().parent
S=D.parent
A=D/'analysis'
sys.path.insert(0,str(S/'extended_30'))
from metrics import assess

def rows(p):
    with p.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def check():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    epochs=rows(D/'run/results.csv')
    assert len(epochs)==30 and all(math.isfinite(float(x)) for r in epochs for x in r.values())
    val=[r for r in rows(D/'manifest.csv') if r['split']=='val']
    old=rows(S/'pilot_02/manifest.csv')
    assert {(r['case'],r['sha256'],r['xyxy']) for r in val if r['source']=='Pathirana'}=={
        (r['case'],r['sha256'],r['xyxy']) for r in old if r['split']=='val'}
    summaries=rows(A/'localization.csv')
    details=rows(A/'cases.csv')
    aps=rows(A/'validation_ap.csv')
    assert len(summaries)==30 and len(details)==80 and len(aps)==6
    for ap in aps:
        if ap['source']=='All':
            row=epochs[int(ap['epoch'])-1]
            print(ap['checkpoint'],'AP replay deltas',
                  [round(float(ap[k])-float(row[v]),7) for k,v in
                   [('AP50','metrics/mAP50(B)'),('AP50_95','metrics/mAP50-95(B)')]])
    for tag in ('last','earliest'):
        preds=json.loads((A/f'{tag}.json').read_text())
        assert len(preds)==8
        for r in summaries:
            if r['checkpoint']!=tag or r['source']!='All':
                continue
            filt=[x for x in details if all(x[key]==r[key] for key in ('checkpoint','limit','cutoff'))]
            assert len(filt)==len({x['case'] for x in filt})==8
            for key in ('valid','invalid','hits','misses','unmatched'):
                assert sum(int(x[key]) for x in filt)==int(r[key])
            assert int(r['valid'])==int(r['hits'])+int(r['unmatched'])
            assert int(r['hits'])+int(r['misses'])==5
            selection={m['case']:[b for b in preds[m['case']]['native'][:int(r['limit'])]
                      if b[4]>=float(r['cutoff'])] for m in val if m['source']=='Pathirana'}
            verified=assess(selection,[m for m in val if m['source']=='Pathirana'])
            for x in filt:
                if x['case'] in selection:
                    assert json.loads(x['matches'])==verified['cases'][x['case']]['hits']
    with ZipFile(D/'combined_816.zip') as z:
        assert z.testzip() is None
    print('PASS all 30 epochs, 8 photos, both checkpoints, 80 case summaries and earlier seven-photo scoring')

if __name__=='__main__':
    check()
