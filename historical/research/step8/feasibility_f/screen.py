"""All-pairs screen of the 63 Islam candidates, independent of original role."""
import sys, csv, json
from pathlib import Path
from itertools import combinations
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'reconciliation'))
from geometry import features,compare,cv,np
from prepare import digest,rows,CLASSES,orientations

if not __debug__:
    raise RuntimeError('Enable checks')
R=D.parents[1]
lock=R/'step7/evaluation_lock/manifest_v2.json'
assert digest(lock)==json.loads((R/'methodology/multiclass_v1/protocol.json').read_bytes())['reference_sha256']
meta=json.loads(lock.read_bytes())
base=R.parent/meta['source_roots']['local_dataset']
e=meta['fit_and_tuning_exclusions']
excluded=set(e['groups'])|{x['provisional_family'] for x in rows(R/'step7/islam_pair_feasibility/candidate_pairs.csv')}
for f in ['expanded/auxiliary_holds.json','initial_positive_only/similarity_holds.json']:
    excluded.update(json.loads((D.parent/f).read_bytes()))
options=rows(D.parent/'reconciliation_c/updated_options.csv')
assert len(options)==107 and all(x['authorized_for_fit']=='no' for x in options)
pilot=json.loads((D.parent/'expanded/assignments.json').read_bytes())
cases={}
for x in options:
    k=x['case']
    if k[0] not in 'TV':
        continue
    item=pilot['shared' if k.startswith('T') else 'validation'][int(k[1:])-1]
    p=base/x['path']
    assert x['group']==item['group'] and x['group'] not in excluded and item['path']==x['path']
    assert x['path'] not in e['local_paths'] and e['islam_capture_series'].lower() not in x['path'].lower()
    assert digest(p)==item['sha256'] and item['sha256'] not in e['exact_image_sha256']
    assert {CLASSES[j] for j in item['class_ids']}=={x['label']}
    im=cv.imdecode(np.frombuffer(p.read_bytes(),np.uint8),0)
    assert im.shape==(640,640)
    cases[k]=dict(features=[features(im,i) for i in (0,1)],boxes=item['boxes'],hashes=orientations(p))
assert len(cases)==63
with (D/'pairs.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['a','b','points','outside','area_pct','phash_distance'])
    for a,b in combinations(sorted(cases),2):
        x,y=cases[a],cases[b]
        best=max(compare(x,y,i) for i in (0,1))
        h=min((u^v).bit_count() for u in x['hashes'] for v in y['hashes'])
        w.writerow([a,b,*best[:3],h])
