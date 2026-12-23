from investigate import *

sys.path.insert(0,str(S))
from similarity import orientations

features = {r['path']:int(r['phash'],16) for r in map(json.loads,(R/'step2/image_features.jsonl').read_text().splitlines())}
held = [r for r in inv if r['group'] in guards]
direct = []
for r in rows:
    hashes = orientations(PHOTOS/r['path'])
    assert hashes[0] == features[r['path']]
    distance,path = min((min((h^features[v['path']]).bit_count() for h in hashes),v['path']) for v in held)
    direct.append(dict(case=r['case'],distance=distance,nearest=path))
save('direct_fingerprints.csv',direct)
near = {r['case'] for r in direct if r['distance']<=12}
near_units = {r['unit'] for r in rows if r['case'] in near}
decisions = []
for r in rows:
    rank = r['pair_rank']
    if r['unit'] in near_units or r['linked_old_pair']=='1':
        decision = 'hold reserved scene'
    elif r['archive_class']=='sewing_error':
        decision = 'hold pilot scene and conflicting tear label'
    elif r['archive_class']=='color_defect':
        decision = 'hold grayscale class'
    elif rank=='16':
        decision = 'priority recheck white button fracture'
    elif rank=='21':
        decision = 'compare ring button with reserved family 14'
    else:
        assert rank in ('6','36','71')
        decision = 'compare plaid garment with reserved families 14 and 34'
    decisions.append(dict(case=r['case'], unit=r['unit'],path=r['path'],sha256=r['sha256'],
        archive_class=r['archive_class'],family=rank,decision=decision,approved=0))
priority = [r for r in decisions if r['family']=='16']
save('dispositions.csv',decisions)
save('priority_review.csv',priority)
prior = read(OUT/'proposed_additions.csv')
original = read(J/'candidate_review.csv')
assert len(prior)==60 and len(original)==991
assert not {r['sha256'] for r in decisions}&(excluded|{r['sha256'] for r in prior+original})
assert len(read(A/'disputed_only.csv'))==30 and len(read(A/'related_hold.csv'))==122
assert len(read(J/'runs.csv'))==18 and all(r['status']=='BLOCKED' for r in read(J/'runs.csv'))
assert json.loads((J/'design.json').read_bytes())['training_enabled'] is False
print(len(held),len(near),Counter(r['decision'] for r in decisions))
