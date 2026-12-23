"""Step 8.9. Rebuild a standalone comparison from the two original archives."""
import base64
import csv
import hashlib
import json
from zipfile import ZipFile
from audit_return import ROOT, ARCHIVE, audit
from metrics import assess, overlap

PILOT = ROOT.parent / 'pilot_02'


def check_labels(src, rows):
    for r in rows:
        stem = r['split'] + '/' + r['case']
        w, h = int(r['width']), int(r['height'])
        labels = src.read('labels/' + stem + '.txt').decode().strip().splitlines()
        refs = json.loads(r['xyxy'])
        assert len(labels) == len(refs)
        for line, ref in zip(labels, refs):
            cls, x, y, a, b = map(float, line.split())
            native = [(x-a/2)*w, (y-b/2)*h, (x+a/2)*w, (y+b/2)*h]
            assert cls == 0 and max(abs(i-j) for i,j in zip(native,ref)) < .01
    for field in ('group','sha256'):
        assert not ({r[field] for r in rows if r['split']=='val'} &
                    {r[field] for r in rows if r['split']=='train'})


def compare():
    audit()
    rows = list(csv.DictReader((PILOT/'manifest.csv').read_text().splitlines()))
    with ZipFile(PILOT/'Pilot_02_20261214_111756.zip') as p, ZipFile(ARCHIVE) as z:
        env = json.loads(z.read('environment.json'))
        old = json.loads(p.read('environment.json'))
        for key in ('dataset_sha256','initial_sha256','torch','ultralytics'):
            assert env[key] == old[key]
        assert hashlib.sha256((PILOT/'pathirana_pilot_02.zip').read_bytes()).hexdigest()==env['dataset_sha256']
        assert p.read('manifest.csv') == z.read('manifest.csv') == (PILOT/'manifest.csv').read_bytes()
        runs = {'Pilot 02 · 1 epoch': json.loads(p.read('validation_predictions.json')),
                '30 epochs · best': json.loads(z.read('best_predictions.json')),
                '30 epochs · final': json.loads(z.read('last_predictions.json'))}
    stats = {name:assess(pred,rows) for name,pred in runs.items()}
    images, table = [], []
    with ZipFile(PILOT/'pathirana_pilot_02.zip') as src:
        check_labels(src,rows)
        for r in rows:
            if r['split']!='val':
                continue
            k = r['case']
            photo = src.read('images/val/'+k+'.jpg')
            assert hashlib.sha256(photo).hexdigest()==r['sha256']
            refs = json.loads(r['xyxy'])
            panels = []
            for name, pred in runs.items():
                s = stats[name]['cases'][k]
                valid = [(i,b) for i,b in enumerate(pred[k],1) if i not in s['invalid_ranks']]
                rank, top = max(valid,key=lambda t:t[1][4])
                best = [max(valid,key=lambda t:overlap(t[1],ref)) for ref in refs]
                ious = [overlap(b,ref) for (_,b),ref in zip(best,refs)]
                invalid = [pred[k][i-1] for i in s['invalid_ranks']]
                w,h = int(r['width']),int(r['height'])
                boundary = sum((x==u and x in (0,w)) or (y==v and y in (0,h))
                               for x,y,u,v,*_ in invalid)
                table.append(dict(case=k,run=name,invalid=len(invalid),collapsed_at_edge=boundary,
                    top_rank=rank,top_score=top[4],top_iou=max((overlap(top,t) for t in refs),default=None),
                    best_iou_per_ref=ious,hits=s['hits'],valid_at_025=sum(b[4]>=.25 for _,b in valid)))
                panels.append(dict(name=name,top=[rank,top],best=best,ious=ious,invalid=len(invalid)))
            images.append(dict(id=k,w=w,h=h,src=base64.b64encode(photo).decode(),refs=refs,panels=panels))
    with (ROOT/'comparison.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    html = (ROOT/'comparison.in').read_text(encoding='utf8')
    (ROOT/'REVIEW.html').write_text(html.replace('__DATA__',json.dumps(images)),encoding='utf8')
    for name in runs:
        subset = [t for t in table if t['run']==name]
        print(name, sum(t['collapsed_at_edge'] for t in subset),sum(t['valid_at_025'] for t in subset))
        for t in subset[:3]:
            print(t['case'],t['top_iou'],t['best_iou_per_ref'])


if __name__=='__main__':
    compare()
