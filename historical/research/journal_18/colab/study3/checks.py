"""Synthetic predictions only. No model construction or fitting."""
from metrics import evaluate,rate,score
import json, zipfile
from pathlib import Path

def check(manifest):
    assert manifest['released'] is False
    rows=[r for r in manifest['items'] if r['split']!='train']
    names=manifest['classes']
    assert len(rows)==80
    assert len({r['case'] for r in rows})==80
    grouped={}
    for r in manifest['items']:
        assert grouped.setdefault(r['component'],r['split'])==r['split']
    empty={r['case']:[] for r in rows}
    m=evaluate(rows,empty,names)
    p=m['points']['0.25']
    assert p['TN']==18 and p['FN']==10 and m['auroc']==.5 and m['calibrated_cutoff'] is None
    assert p['defect_precision']['value'] is None
    assert abs(p['false_alarm']['exact95'][1]-.185302)<1e-5
    perfect={r['case']:[dict(score=.25,label='visible_stain',xyxy=b) for b in r['boxes']] for r in rows}
    m=evaluate(rows,perfect,names)
    p=m['points']['0.25']
    assert p['TP']==10 and m['points']['0.30']['TP']==0 and m['calibrated_cutoff']==.25
    assert p['localization_boxes']['matches']==20 and m['supplement']['stain_AP50_95']==1
    assert m['auroc']==1 and abs(p['recall']['exact95'][0]-.691503)<1e-5
    assert p['liu']['printed']['rate']['total']==p['liu']['lattice']['rate']['total']==11
    r=next(x for x in rows if x['split']=='panel' and x['boxes'])
    dup=dict(score=.9,label='hole',xyxy=r['boxes'][0])
    bad={**empty,r['case']:[dup,dup]}
    p=evaluate(rows,bad,names)['points']['0.25']
    assert p['localization_boxes']['matches']==1 and p['stain_boxes']['matches']==0
    dup['xyxy']=[0,0,1,1]
    p=evaluate(rows,bad,names)['points']['0.25']
    assert p['TP']==1 and p['localized']['count']==0
    for wrong in [{},dict(empty,invalid=[]),{**empty,r['case']:None}]:
        try:
            evaluate(rows,wrong,names)
        except ValueError:
            continue
        raise AssertionError('Coverage failure accepted')
    print('Synthetic scoring checks passed. No detector results.')

if __name__=='__main__':
    with zipfile.ZipFile('inputs.zip') as z:
        check(json.loads(z.read('manifest.json')))
