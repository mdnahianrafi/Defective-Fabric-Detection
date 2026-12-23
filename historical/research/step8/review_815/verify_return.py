"""Reconcile the completed 8.15 export with the exact page and 8.14 cohort."""
import base64
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from PIL import Image

D = Path(__file__).resolve().parent
S = D.parent
R = S.parent
if not __debug__:
    raise RuntimeError('Enable assertions')

def index(path):
    with path.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    data = {r['case']: r for r in rows}
    assert len(rows) == len(data)
    return data

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

raw = (D/'step_8_15_review.json').read_bytes()
assert sha(raw)=='ae52a410fbeae9b5c989f21fcbe04330a49fe0f13e515780f54d49c8c88af888'
review = json.loads(raw)
html = (D/'REVIEW.html').read_text(encoding='utf8')
photos, _ = json.JSONDecoder().raw_decode(html.split('const photos=',1)[1])
images = [base64.b64decode(p.pop('src').split(',',1)[1],validate=True) for p in photos]
assert review['token']==sha(json.dumps(photos,sort_keys=True).encode())
assert review['step']=='8.15' and review['version']==1
queue = index(S/'completeness_814/verification_queue.csv')
coverage = index(S/'completeness_814/coverage.csv')
options = index(S/'reconciliation_c/updated_options.csv')
assert len(photos)==len(queue)==len(review['answers'])==review['completed']==38
assert {p['id'] for p in photos}==queue.keys()
assert len(coverage)==72 and queue.keys()<=coverage.keys()
lock=(R/'step7/evaluation_lock/manifest_v2.json').read_bytes()
assert sha(lock)==json.loads((R/'methodology/multiclass_v1/protocol.json').read_bytes())['reference_sha256']
ref=json.loads(lock)
base=R.parent/ref['source_roots']['local_dataset']
excluded=ref['fit_and_tuning_exclusions']
labels={'broken_button','sewing_error','hole','visible_stain'}
answers={}
for a,p,image in zip(review['answers'],photos,images,strict=True):
    k=a['id']
    assert all(a[t]==p[t] for t in ('id','width','height','sha256'))
    assert sha(image)==a['sha256']==coverage[k]['sha256']
    with Image.open(io.BytesIO(image)) as im:
        assert im.size==(a['width'],a['height'])
        im.load()
    assert a['done'] is True and a['checked'] is True
    assert a['first'] and set(a['first'])<=labels|{'none','unsure'}
    assert queue[k]['unit']==coverage[k]['unit'] and queue[k]['role']==coverage[k]['role']
    for b in a['boxes']:
        x,y,u,v=b['xyxy']
        assert b['type'] in labels and 0<=x<u<=a['width'] and 0<=y<v<=a['height']
    if a['decision']=='Correct':
        assert a['final']=='Visible targets' and a['boxes']==list(p['sets'].values())[-1]
        assert {b['type'] for b in a['boxes']}=={queue[k]['target']}
    else:
        assert a['decision']==a['final']=='Uncertain' and a['notes'].strip()
    if set(a['first'])!={b['type'] for b in a['boxes']} or k=='C01':
        assert a['notes'].strip()
    answers[k]=a

records=[]
for k,r in coverage.items():
    p=options[k]['path']
    assert p not in excluded['local_paths'] and r['sha256'] not in excluded['exact_image_sha256']
    assert options[k]['group'] not in excluded['groups'] and sha((base/p).read_bytes())==r['sha256']
    if k in answers:
        a=answers[k]
        hold=a['decision']=='Uncertain'
        target='unresolved' if hold else queue[k]['target']
        count=0 if hold else len(a['boxes'])
        first=' | '.join(a['first'])
        evidence=a['decision']
    else:
        assert r['disposition'] in ('negative candidate','positive candidate')
        count=int(r['boxes'])
        target='visible_stain' if count else 'no visible target'
        first=''
        evidence='8.14 whole-image review'
    records.append(dict(case=k,source=r['source'],role=r['role'],unit=r['unit'],first=first,
                        evidence=evidence,target=target,accepted_boxes=count,
                        disposition='hold' if target=='unresolved' else 'development candidate'))
assert len({r['sha256'] for r in coverage.values()})==72
assert not ({r['unit'] for r in records if r['role']=='train'} &
            {r['unit'] for r in records if r['role']=='val'})
print('Judgments',Counter(a['decision'] for a in answers.values()))
print('Changed or unresolved',[(r['case'],r['first'],r['target']) for r in records if r['first'] and r['first']!=r['target']])
for role in ('train','val'):
    group=[r for r in records if r['role']==role and r['disposition']!='hold']
    print(role,len(group),len({r['unit'] for r in group}),sum(r['accepted_boxes'] for r in group),
          Counter(r['target'] for r in group))
    print('Units',Counter(t for t,u in {(r['target'],r['unit']) for r in group}))
with (D/'reviewed_coverage.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
