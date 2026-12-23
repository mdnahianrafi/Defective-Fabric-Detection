import csv,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
def rows(name):
    return list(csv.DictReader((D/name).open(encoding='utf-8-sig')))
a=rows('inventory.csv')
assert len(a)==len({r['path'] for r in a})==5928
choices=[r for r in a if r['status']=='needs whole-photo review' and r['linked_groups']=='0']
assert len(choices)==209 and len({r['group'] for r in choices})==209
choices.sort(key=lambda r:hashlib.sha256(('820|'+r['group']).encode()).digest())
with (D/'pathirana_queue.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['batch','group','path','sha256'],extrasaction='ignore')
    w.writeheader()
    for i,r in enumerate(choices):
        w.writerow(dict(r,batch=i//24+1))
review=rows('reviewed.csv')
assert len(review)==99
for r in review:
    assert (r['target']=='no visible target')==(not json.loads(r['xyxy']))
assert sum(len(json.loads(r['xyxy'])) for r in review if r['role']=='train')==58
ids={r['group'] for r in rows('review_key.csv')}
print('internal links',sum(r['left'] in ids and r['right'] in ids for r in rows('similarity.csv')))
print('initial holds',ids & set(json.loads((D.parent/'initial_positive_only/similarity_holds.json').read_bytes())))
print('prior val',[(r['reviewed_case'],r['prior_pilot']) for r in a if r['status']=='reviewed val' and r['prior_pilot']])
