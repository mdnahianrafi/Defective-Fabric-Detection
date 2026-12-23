from pathlib import Path
from contextlib import ExitStack
import csv, hashlib, io, json, pickletools, sys, zipfile

here = Path(__file__).resolve().parent
package = here.parent
sys.path.insert(0, str(package))
from metrics import evaluate, maximum

def save(name, records):
    with (here/name).open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)

def epoch(raw):
    # Inspect the leading scalar without executing pickle.
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        key = next(k for k in z.namelist() if k.endswith('/data.pkl'))
        ops = pickletools.genops(z.read(key))
        for op, value, pos in ops:
            if value == 'epoch':
                for op, value, pos in ops:
                    if op.name not in ('BINPUT','LONG_BINPUT','MEMOIZE'):
                        assert isinstance(value,int)
                        return value
    raise ValueError('Missing epoch')

def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return abs(a-b)<1e-10 if isinstance(a,float) else a==b

with (package/'inputs.zip').open('rb') as f:
    sha = hashlib.file_digest(f,'sha256').hexdigest()
with zipfile.ZipFile(package/'inputs.zip') as z:
    manifest = json.loads(z.read('manifest.json'))
rows = [r for r in manifest['items'] if r['split']!='train']
assert len(rows)==80
results, photos, checks = [], [], []
with ExitStack() as stack:
    files = {}
    for part in ('001','002'):
        path = package.parent/f'{sha}-20261219T103417Z-1-{part}.zip'
        z = stack.enter_context(zipfile.ZipFile(path))
        for name in z.namelist():
            assert name.startswith(sha+'/') and name not in files
            files[name] = z
    runs = sorted({name.split('/')[1] for name in files})
    assert set(runs).issubset({r['run_id'] for r in manifest['schedule']})
    print(len(files),'files',len(runs),'runs')
    for run in runs:
        model, seed, arm = run.rsplit('_',2)
        def get(name):
            key = f'{sha}/{run}/{name}'
            return files[key].read(key)
        mark = json.loads(get('complete.json'))
        assert mark['run']==run and mark['inputs']==sha
        checkpoint = 'last.ckpt' if model.startswith('RF_') else 'last.pt'
        for name in ('predictions.json','metrics.json',checkpoint):
            raw = get('fit/weights/last.pt' if model=='YOLO26n' and name==checkpoint else name)
            assert hashlib.sha256(raw).hexdigest()==mark['hashes'][name]
        if model=='YOLO26n':
            log = list(csv.DictReader(io.StringIO(get('fit/results.csv').decode())))
            assert [int(x['epoch']) for x in log]==list(range(1,51))
            evidence = 'results.csv 1-50'
        elif model.startswith('RF_'):
            log = list(csv.DictReader(io.StringIO(get('metrics.csv').decode())))
            assert [int(x['epoch']) for x in log if x['val/mAP_50']]==list(range(50))
            config = json.loads(get('training_config.json'))['train_config']
            assert config['epochs']==50 and config['seed']==int(seed)
            assert epoch(raw)==49 and epoch(get('checkpoint_49.ckpt'))==49
            evidence = 'metrics.csv 0-49 and both checkpoints 49'
        else:
            assert epoch(raw)==50
            previous = epoch(get('previous.pt'))
            evidence = f'last.pt 50 and previous.pt {previous}'
        del raw
        checks.append(dict(run=run,epochs=evidence,weights=mark['hashes'][checkpoint],metrics=mark['hashes']['metrics.json'],predictions=mark['hashes']['predictions.json']))
        pred = json.loads(get('predictions.json'))
        m = evaluate(rows,pred,manifest['classes'])
        assert same(m,json.loads(get('metrics.json'))),run
        for key,p in m['points'].items():
            b = p['localization_boxes']
            rec = dict(model=model,seed=seed,arm=arm,point=key,threshold=p['threshold'],
                       TP=p['TP'],FP=p['FP'],TN=p['TN'],FN=p['FN'],F1=p['defect_f1'],clean_F1=p['clean_f1'],
                       balanced=p['balanced_accuracy'],AUROC=m['auroc'],box_hits=b['matches'],box_predictions=b['predictions'],
                       box_precision=b['precision'],box_recall=b['recall'],typed_hits=p['stain_boxes']['matches'],
                       AP50=m['supplement']['stain_AP50'],AP5095=m['supplement']['stain_AP50_95'])
            for rate in ('accuracy','defect_precision','recall','specificity','false_alarm','localized','stain_localized'):
                rec[rate] = p[rate]['value']
                rec[rate+'_low'],rec[rate+'_high'] = p[rate]['exact95'] or (None,None)
            for texture in ('printed','lattice'):
                rec[texture] = len(p['liu'][texture]['cases'])
            results.append(rec)
        maps = {a['case']:a for a in m['points']['0.25']['photos']}
        for r in rows:
            case = r['case']
            boxes = pred[case]
            photos.append(dict(run=run,case=case,split=r['split'],target=r['target'],texture=r['texture'],
                score=maximum(boxes),flagged=int(maximum(boxes)>=.25),references=len(r['boxes']),
                matches=maps.get(case,{}).get('matches',''),labels=' '.join(sorted({b['label'] for b in boxes if b['score']>=.25}))))
        print(run,evidence,flush=True)
assert len({r['weights'] for r in checks})==9
save('verification.csv',checks)
save('metrics.csv',results)
save('photos.csv',photos)

