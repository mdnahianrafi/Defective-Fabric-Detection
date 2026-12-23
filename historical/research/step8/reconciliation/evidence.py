"""Step 8.6. Reconstruct development evidence without modifying any original split."""
import csv
from collections import defaultdict, Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHOD = ROOT/'methodology/multiclass_v1'
sys.path.insert(0, str(HERE.parent))
from prepare import annotations, CLASSES, rows
from similarity import orientations


def read(p):
    return json.loads(p.read_bytes())


def write(name, data):
    with (HERE/name).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def overlap(a, b):
    area = lambda r: max(0,r[2]-r[0])*max(0,r[3]-r[1])
    inter = area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    return inter/(area(a)+area(b)-inter)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    lock = ROOT/'step7/evaluation_lock/manifest_v2.json'
    assert sha256(lock.read_bytes()).hexdigest()==read(METHOD/'protocol.json')['reference_sha256']
    e = read(lock)['fit_and_tuning_exclusions']
    base = ROOT.parent/read(lock)['source_roots']['local_dataset']
    old = read(HERE.parent/'expanded/assignments.json')
    items = rows(ROOT/'step5/islam_matches.csv')
    by_path = {x['path']:x for x in items}
    by_group = defaultdict(list)
    blocked = set(e['groups'])
    for r in items:
        by_group[r['screened_group']].append(r['path'])
        if r['path'] in e['local_paths'] or r['sha256'] in e['exact_image_sha256'] or e['islam_capture_series'].lower() in r['path'].lower():
            blocked.add(r['screened_group'])
    screened = {x['provisional_family'] for x in rows(ROOT/'step7/islam_pair_feasibility/candidate_pairs.csv')}
    roles = {x['group']:'auxiliary_hold' for x in rows(METHOD/'holds_index.csv')}
    roles.update({g:'button_hold' for g in read(HERE.parent/'initial_positive_only/similarity_holds.json')})
    roles.update({x['group']:k for k in ['shared','validation'] for x in old[k]})
    roles.update({g:'screened' for g in screened})
    roles.update({g:'excluded_v2' for g in blocked})
    assert set(by_group)<=roles.keys()
    labels = annotations()
    def original(path):
        return [[CLASSES[i], *b] for i,b in labels[by_path[path]['member']]]
    def verify(path, digest):
        assert path not in e['local_paths'] and digest not in e['exact_image_sha256']
        assert sha256((base/path).read_bytes()).hexdigest()==digest
    review_docs = {}
    for step, keys, raw in [
        (3,rows(ROOT/'step3/custody_only/sample_key.csv'),ROOT/'step3/submissions/4c8b3a4a09fc/reviewer_A_labels_original.json'),
        (6,read(ROOT/'step6/custody_only/sample_key.json')['records'],ROOT/'step6/submissions/718cd5ae5f2b/step6_reviewer_A_labels (3).json')]:
        data = read(raw)['records']
        for x in keys:
            review_docs[x['image_id']] = (x,data[x['image_id']])
    review = {}
    for r in rows(METHOD/'review_index.csv'):
        key,ans = review_docs[r['image']]
        ident = r['image'][6:]
        path = key['path']
        ref = original(path) if r['source']=='Islam' else []
        box = [[o['label'],*[o[k] for k in ('x_min','y_min','x_max','y_max')]] for o in ans['objects']]
        assert all(0<=b[1]<b[3]<=ans['width'] and 0<=b[2]<b[4]<=ans['height'] for b in box)
        assert all(r['group']==by_path[path]['screened_group'] for _ in ref)
        protected = r['group'] in (blocked|screened)
        if not protected:
            verify(path,key.get('sha256',key.get('source_sha256')))
        review[ident] = dict(**r, path=None if protected else path,source_boxes=ref,human=box,
                             best_iou=[round(max((overlap(a[1:],b[1:]) for a in ref),default=0),3) for b in box] if ref else [],
                             width=ans['width'],height=ans['height'])
    assert len(review)==80
    watch = ['7982','7984','7938','7939','8268','7936']
    scene = {}
    for key in watch:
        rec, = [r for k in ['shared','validation'] for r in old[k] if Path(r['path']).name.startswith('IMG_'+key+'_')]
        group = rec['group']
        paths = sorted(by_group[group],key=lambda p:(p!=rec['path'],p))
        scene[key] = dict(group=group, role=roles[group], paths=paths, boxes=[original(p) for p in paths])
        for p in paths:
            verify(p,by_path[p]['sha256'])
    holds = [r for r in rows(METHOD/'holds_index.csv') if 'Hole' in r['source_labels'].split('|')]
    holes = []
    for i,r in enumerate(holds,1):
        g = r['group']
        assert roles[g]=='auxiliary_hold'
        paths = sorted(by_group[g])
        for p in paths:
            verify(p,by_path[p]['sha256'])
        choices = [p for p in paths if any(t[0]=='Hole' for t in original(p))]
        rep = next((p for p in choices if 'augmented' not in p.lower()), choices[0])
        holes.append(dict(id=f'H{i:02}',group=g,review=r['earlier_review_ids'],reason=r['reason'],
                          paths=paths,rep=rep,boxes=original(rep)))
    assert len(holes)==78
    facts = dict(review=review,scene=scene,holes=holes)
    (HERE/'evidence.json').write_text(json.dumps(facts,indent=1)+'\n',encoding='utf-8')
    print('Non-protected reviews',sum(bool(x['path']) for x in review.values()),'scene variants', {k:len(x['paths']) for k,x in scene.items()},'held variants',sum(len(h['paths']) for h in holes))

    ph = {r['path']:int(r['phash'],16) for r in map(json.loads,(ROOT/'step2/image_features.jsonl').read_text().splitlines())}
    reference = [(r['path'],r['screened_group'],ph[r['path']]) for r in items]
    matches = []
    for h in holes:
        best = {}
        for p in h['paths']:
            hashes = orientations(base/p)
            assert hashes[0]==ph[p]
            for q,g,d in reference:
                if g==h['group']:
                    continue
                distance = min((v^d).bit_count() for v in hashes)
                if distance<=12 and (g not in best or distance<best[g][0]):
                    best[g]=(distance,p,q)
        for g,(distance,p,q) in sorted(best.items()):
            matches.append(dict(id=h['id'],group=h['group'],other_group=g,role=roles[g],
                                distance=distance,variant=p,match=q if g not in blocked|screened else 'protected'))
    write('similarity_links.csv',matches)
    assert all(any(t['group']==h['group'] and t['other_group']==h['conflicting_group'] for t in matches)
               for h in holds if h['conflicting_group'])
    print('Matched group links', len(matches),Counter(x['role'] for x in matches))


if __name__=='__main__':
    main()
