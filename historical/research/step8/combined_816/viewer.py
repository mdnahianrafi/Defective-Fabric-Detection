"""Generate an offline report from actual validation predictions only."""
import base64
import csv
import json
from pathlib import Path

D=Path(__file__).resolve().parent
out=D/'analysis'
def rows(path):
    with path.open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))

def build():
    images=[]
    preds={tag:json.loads((out/f'{tag}.json').read_text()) for tag in ['last','earliest']}
    epochs=rows(D/'run/results.csv')
    series=[[int(r['epoch']),float(r['train/box_loss']),float(r['val/box_loss']),
             float(r['metrics/mAP50(B)']),float(r['metrics/mAP50-95(B)'])] for r in epochs]
    for r in rows(D/'manifest.csv'):
        if r['split']!='val':
            continue
        k=r['case']
        pic=(D/'dataset/images/val'/f'{k}.jpg').read_bytes()
        images.append(dict(key=k,w=int(r['width']),h=int(r['height']),source=r['source'],
            target=r['target'].replace('_',' '),refs=json.loads(r['xyxy']),
            src=base64.b64encode(pic).decode(),
            predictions={tag:values[k]['native'] for tag,values in preds.items()}))
    assert len(images)==8 and len(series)==30
    info=dict(images=sorted(images,key=lambda r:(not r['refs'],r['key'])),series=series,
        summary=rows(out/'localization.csv'),ap=rows(out/'validation_ap.csv'))
    html=(D/'viewer.in').read_text(encoding='utf8').replace('__DATA__',json.dumps(info,separators=(',',':')))
    (out/'REVIEW.html').write_text(html,encoding='utf8')

if __name__=='__main__':
    build()
