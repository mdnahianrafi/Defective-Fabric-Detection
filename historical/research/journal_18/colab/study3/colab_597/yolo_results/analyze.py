from pathlib import Path
import sys,csv,zipfile,hashlib,io,json,math
from statistics import mean
from collections import Counter
here=Path(__file__).resolve().parent
package=here.parent
sys.path.insert(0,str(package))
from metrics import evaluate
archive=Path('D:/suits/b6b258a27463536ab7178b2c066cfe80a46c9b6ddfe9b71ccd063069926990cb-20261218T160330Z-1-001.zip')
with (package/'inputs.zip').open('rb') as stream:
    sha=hashlib.file_digest(stream,'sha256').hexdigest()
with zipfile.ZipFile(package/'inputs.zip') as z:
    manifest=json.loads(z.read('manifest.json'))
rows=[r for r in manifest['items'] if r['split']!='train']
assert len(rows)==80
def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: compare(x[k],y[k])
    elif isinstance(x,(tuple,list)):
        assert len(x)==len(y)
        for a,b in zip(x,y): compare(a,b)
    elif isinstance(x,float): assert math.isclose(x,y,abs_tol=1e-10), (x,y)
    else: assert x==y,(x,y)

def save(name,items):
    with (here/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=items[0])
        writer.writeheader()
        writer.writerows(items)

results=[]
photos=[]
settings=[]
checkpoints=set()
with zipfile.ZipFile(archive) as z:
    assert len(z.namelist())==len(set(z.namelist()))==48
    for run in sorted(r['run_id'] for r in manifest['schedule'] if r['model']=='YOLO26n'):
        _,seed,arm=run.split('_')
        def get(name):return z.read(f'{sha}/{run}/{name}')
        mark=json.loads(get('complete.json'))
        assert mark['run']==run and mark['inputs']==sha
        for name in ['metrics.json','predictions.json','last.pt']:
            raw=get('fit/weights/last.pt' if name=='last.pt' else name)
            assert hashlib.sha256(raw).hexdigest()==mark['hashes'][name]
        checkpoints.add(mark['hashes']['last.pt'])
        assert get('fit/weights/best.pt')
        args=dict(line.split(': ',1) for line in get('fit/args.yaml').decode().splitlines() if ': ' in line)
        assert args['seed']==seed and args['data'].endswith('/'+arm+'/data.yaml')
        settings.append(args)
        env=get('environment.txt').decode().splitlines()
        assert all(k in env for k in ('Tesla T4','torch==2.11.0','torchvision==0.26.0','ultralytics==8.4.236'))
        log=list(csv.DictReader(io.StringIO(get('fit/results.csv').decode())))
        assert [int(r['epoch']) for r in log]==list(range(1,51))
        pred=json.loads(get('predictions.json'))
        metrics=evaluate(rows,pred,manifest['classes'])
        compare(metrics,json.loads(get('metrics.json')))
        for key,p in metrics['points'].items():
            row=dict(seed=seed,arm=arm,point=key,threshold=p['threshold'],tp=p['TP'],fp=p['FP'],tn=p['TN'],fn=p['FN'],
                accuracy=p['accuracy']['value'],balanced=p['balanced_accuracy'],precision=p['defect_precision']['value'],
                recall=p['recall']['value'],f1=p['defect_f1'],clean_f1=p['clean_f1'],localized=p['localized']['count'],
                typed=p['stain_localized']['count'],boxes=p['localization_boxes']['matches'],typed_boxes=p['stain_boxes']['matches'],
                printed=p['liu']['printed']['rate']['count'],lattice=p['liu']['lattice']['rate']['count'],auc=metrics['auroc'],
                ap50=metrics['supplement']['stain_AP50'],ap5095=metrics['supplement']['stain_AP50_95'],
                val_ap50=float(log[-1]['metrics/mAP50(B)']),val_ap5095=float(log[-1]['metrics/mAP50-95(B)']),seconds=float(log[-1]['time']))
            results.append(row)
            if key=='0.25':
                for r in rows:
                    if r['split']=='cal':continue
                    case=r['case']
                    boxes=pred[case]
                    photo=next((v for v in p['photos'] if v['case']==case),{})
                    photos.append(dict(run=run,case=case,source=r['source'],texture=r['texture'],target=r['target'],maximum=max((b['score'] for b in boxes),default=0),hits=photo.get('matches',0),typed=photo.get('stain_matches',0),labels=' '.join(sorted({b['label'] for b in boxes if b['score']>=.25}))))
assert len(checkpoints)==6
print('varying arguments',[k for k in settings[0] if len({s.get(k) for s in settings})>1])
save('scores.csv',results)
save('photos.csv',photos)
for key in ['0.25','validation']:
    for r in results:
        if r['point']==key:print(*(round(r[k],4) for k in ('threshold','tp','fp','localized','typed','boxes','typed_boxes','printed','lattice','auc','ap50','ap5095','seconds')))
for arm in ['baseline','diverse']:
    current=[r for r in results if r['arm']==arm and r['point']=='0.25']
    print(arm,{k:round(mean(r[k] for r in current),4) for k in list(results[0])[4:]})
for key in dict.fromkeys(r['point'] for r in results):
    print(key,[[sum(r[k] for r in results if r['point']==key and r['arm']==arm) for k in ['fp','tp','localized','printed','lattice']] for arm in ['baseline','diverse']])

