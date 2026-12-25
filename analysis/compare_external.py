"""Recompute the post hoc comparison at the original 0.25 operating point."""
import csv
import json
from collections import Counter
from itertools import combinations, groupby
from pathlib import Path

from metrics import iou, ratio, supplement, class_ap, validate

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / 'evidence/external'
DEV = ROOT / 'evidence/study3'
MODELS = {'YOLO26n': 'yolo', 'FasterRCNN_ResNet50_FPN_v2': 'faster', 'RF_DETR_Nano': 'rf'}
ARMS = ['baseline', 'diverse']
CUTOFF = .25


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def audit(selection):
    rows = read(ROOT/'manifests/study3_manifest.json')['items']
    assert Counter(r['split'] for r in rows) == dict(train=612, cal=30, panel=28, stress=22)
    counts = Counter((r['role'], r['source'], r['texture'], bool(r['boxes']))
                     for r in rows if r['split']=='train')
    assert counts == {('shared','Islam','',True):351, ('shared','Islam','',False):5,
                      ('shared','Pathirana','',True):173, ('shared','Pathirana','',False):36,
                      ('shared','Liu','lattice',False):17, ('baseline_only','Liu','lattice',False):15,
                      ('diverse_only','Liu','printed',False):15}
    for key in ['sha256','group','component']:
        sets = [{r[key] for r in rows if r['split']==part} for part in ('train','cal','panel','stress')]
        assert all(a.isdisjoint(b) for a,b in combinations(sets,2))
    assert len(set(r['sha256'] for r in rows)) == 692
    assert len(selection)==len({s[3] for s in selection})==164
    assert {r['sha256'] for r in rows}.isdisjoint(s[3] for s in selection)


def photo(case, positive, detections):
    score = max((b['score'] for b in detections), default=0.)
    n = sum(b['score']>=CUTOFF for b in detections)
    return case, positive, score, n


def summarize(rows):
    pos = sum(y for _,y,_,_ in rows)
    neg = len(rows)-pos
    tp = sum(y and n>0 for _,y,_,n in rows)
    fp = sum(not y and n>0 for _,y,_,n in rows)
    tn, fn = neg-fp, pos-tp
    roc, auc = [], None
    if pos and neg:
        roc = [(0.,0.)]
        x = y = 0
        for _, group in groupby(sorted(rows,key=lambda r:-r[2]),key=lambda r:r[2]):
            for _,actual,_,_ in group:
                y += int(actual)
                x += int(not actual)
            roc.append((x/neg,y/pos))
        auc = sum((b-a)*(v+u)/2 for (a,u),(b,v) in zip(roc,roc[1:]))
    return dict(n=len(rows), TP=tp,TN=tn,FP=fp,FN=fn,correct=tp+tn,
                accuracy=(tp+tn)/len(rows),precision=ratio(tp,tp+fp),recall=ratio(tp,pos),
                specificity=ratio(tn,neg),F1=ratio(2*tp,2*tp+fp+fn),AUROC=auc,
                false_boxes_per_negative=ratio(sum(n for _,y,_,n in rows if not y),neg),
                roc=roc)


def localization(selection, outputs):
    """Score each mapped category across all 44 BDFD9 photos, including cross-class errors."""
    gt = read(EXT/'reference_boxes.json')
    result = {}
    for category in ('hole','visible_stain'):
        refs, preds = [], {}
        typed = localized = 0
        for (source,label,_,h),row in zip(selection,outputs):
            if source!='BDFD9':
                continue
            refs.append(dict(case=h,boxes=[gt[h]] if label==category else []))
            preds[h] = [dict(label=category,score=b['score'],xyxy=b['box'])
                        for b in row['detections'] if b['label']==category.replace('_',' ')]
            if label==category:
                matches = [b for b in row['detections'] if b['score']>=CUTOFF and iou(b['box'],gt[h])>=.5]
                localized += bool(matches)
                typed += any(b['label']==category.replace('_',' ') for b in matches)
        ap50,mean,_ = class_ap(refs,preds,category)
        result[category] = dict(localized=localized,typed=typed,AP50=ap50,AP5095=mean)
    return result


def compare(model,arm,selection):
    run = f'{model}_20261213_{arm}'
    outputs = lines(EXT/(run+'.jsonl'))
    receipt = read(DEV/run/'complete.json')['hashes']
    assert outputs[0]['checkpoint'] in [v for k,v in receipt.items() if k.endswith(('last.pt','last.ckpt'))]
    assert len(outputs)==164 and len({r['checkpoint'] for r in outputs})==1
    assert all(r['run']==run and r['sha256']==s[3] for r,s in zip(outputs,selection))
    if arm=='baseline':
        previous = sum([lines(EXT/f'{tag}_{MODELS[model]}.jsonl') for tag in ('local','knit')],[])
        assert len(previous)==164
        for old,new in zip(previous,outputs):
            assert old['sha256']==new['sha256']
            assert [b for b in new['detections'] if b['score']>=CUTOFF]==old['detections'], old['name']
    groups = {'External':[], 'Without empty labels':[]}
    classes = {name.replace('_',' ') for name in read(DEV/'reference.json')['classes']}
    for (src,label,_,h), row in zip(selection,outputs):
        ds = row['detections']
        assert len(ds)<=100
        for b in ds:
            x,y,u,v = b['box']
            assert 0<=x<u<=1 and 0<=y<v<=1 and b['label'] in classes
        assert all(.001<=b['score']<=1 for b in ds) and ds==sorted(ds,key=lambda b:-b['score'])
        record = photo(h,label not in ('empty','0. Normal'),ds)
        for key in ['External',src,src+' / '+label]:
            groups.setdefault(key,[]).append(record)
        if label!='empty':
            groups['Without empty labels'].append(record)
    pred = read(DEV/run/'predictions.json')
    ref = read(DEV/'reference.json')
    refs = ref['items']
    validate(refs,pred,ref['classes'])
    for split,name in [('panel','Pathirana'),('stress','Liu')]:
        groups[name] = [photo(r['case'],bool(r['boxes']),pred[r['case']]) for r in refs if r['split']==split]
    groups['Combined'] = groups['External']+groups['Pathirana']
    metrics = {k:summarize(v) for k,v in groups.items()}
    assert metrics['External']['TN']+metrics['External']['FP']==60
    if arm=='baseline':
        assert metrics['External']['correct']==dict(yolo=101,faster=107,rf=117)[MODELS[model]]
    loc = localization(selection,outputs)
    for cat,vals in loc.items():
        metrics['BDFD9 / '+cat].update(vals)
    for col in ('AP50','AP5095'):
        metrics['BDFD9']['m'+col] = sum(v[col] for v in loc.values())/2
    ap = supplement([r for r in refs if r['split']=='panel'],pred)
    metrics['Pathirana'].update(AP50=ap['stain_AP50'], AP5095=ap['stain_AP50_95'])
    return metrics,groups


def main():
    selection = sum([read(EXT/f'{tag}_selection.json') for tag in ('local','knit')],[])
    audit(selection)
    results,table = {},[]
    for model in MODELS:
        results[model] = {}
        for arm in ARMS:
            metrics,groups = compare(model,arm,selection)
            results[model][arm] = metrics
            if arm=='baseline':
                base = groups
            for key,values in metrics.items():
                pairs = list(zip(base[key],groups[key]))
                assert all(a[:2]==b[:2] for a,b in pairs)
                if arm=='diverse':
                    values['corrected'] = sum((bool(a[3])!=a[1]) and (bool(b[3])==b[1]) for a,b in pairs)
                    values['regressed'] = sum((bool(a[3])==a[1]) and (bool(b[3])!=b[1]) for a,b in pairs)
                    assert values['correct']-results[model]['baseline'][key]['correct']==values['corrected']-values['regressed']
                table.append(dict(model=model,arm=arm,group=key,**{k:v for k,v in values.items() if k!='roc'}))
            print(model,arm,metrics['External']['correct'],metrics['Combined']['correct'])
    with (EXT/'paired_metrics.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in table for k in r)))
        writer.writeheader()
        writer.writerows(table)
    (ROOT/'results/paired_external.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
