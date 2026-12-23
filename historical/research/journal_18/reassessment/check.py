"""Audit proposal counts and separate direct similarity matches from broad warnings."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json

D = Path(__file__).resolve().parent
J = D.parent
R = J.parent
S = R / 'step8'


def read(path):
    with (D / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, records):
    with (D / path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def hashes(records):
    values = {x['sha256'] for x in records}
    assert len(records) == len(values)
    return values


if not __debug__:
    raise RuntimeError('Run with assertions enabled')
inputs = read(J / 'input_hashes.csv')
for item in inputs:
    with (R / item['file']).open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == item['sha256'], item['file']
config = json.loads((J / 'design.json').read_bytes())
assert config['training_enabled'] is False
assert all(config[k] is None for k in ('approved_training_manifests','validation_manifest','independent_test_manifest'))
prior = read(J / 'candidate_review.csv')
decisions = read('decisions.csv')
priority = read('priority_additions.csv')
later = read('indirect_additions.csv')
all_new = read('conditional_additions.csv')
pathirana = read('pathirana_review.csv')
expanded = read('expanded_candidates.csv')
assert len(decisions) == 1776 and hashes(decisions) == hashes(read(J / 'outside_A.csv'))
assert sum(int(r['verified_file']) for r in decisions) == 1169
assert len(read('sheets/index.csv')) == len({r['case'] for r in read('sheets/index.csv')}) == 719
assert len(prior) == 991 and len(priority) == 42 and len(later) == 53
assert hashes(priority).isdisjoint(hashes(later))
assert hashes(priority) | hashes(later) == hashes(all_new)
assert hashes(all_new) == {r['sha256'] for r in decisions if r['decision'].startswith('conditional')}
assert len(pathirana) == 104 and all(x['admitted'] == '0' for x in pathirana)
assert Counter(x['task'] for x in pathirana) == {'scene hold':44, 'review draft':39, 'whole photo judgment':21}
for family in {x['compare'] for x in pathirana if x['compare']}:
    assert len({bool(x['hold']) for x in pathirana if x['compare'] == family}) == 1
assert sum(len(json.loads(x['xyxy'])) for x in pathirana) == 127
assert len(read('disputed_only.csv')) == 30 and len(read('related_hold.csv')) == 122
assert hashes(read('disputed_only.csv') + read('related_hold.csv')) == hashes(read(J / 'dispute_hold.csv'))
full = decisions + read(S / 'reconciliation_821m/fold_full_train.csv') + read(S / 'reconciliation_821m/fold_full_held.csv')
assert len(hashes(full)) == 2926
archive_train = {x['unit'] for x in priority} - {x['unit'] for x in full if x['archive_split'] != 'train'}
first = [x for x in priority if x['unit'] in archive_train]
assert len(archive_train) == 5 and len(first) == 21 and not any(int(x['augmented']) for x in first)
assert hashes([x for x in full if x['unit'] in archive_train]) == hashes(first)
for name, n, nboxes, extra, schedule in [
    ('priority',1033,1236,priority,'priority'), ('expanded',1086,1292,all_new,'conditional')
]:
    records = read(name + '_candidates.csv')
    boxes = read(name + '_boxes.csv')
    counts = Counter(x['case'] for x in boxes)
    assert len(records) == n and len(boxes) == nboxes and hashes(records) == hashes(prior) | hashes(extra)
    assert sum(x['target'] == 'background' for x in records) == 90
    assert all(x['approved'] == '0' and counts[x['case']] == int(x['boxes']) for x in records)
    assert all(x['proposed_use']=='shared' for x in records if x['origin']!='previous')
    runs = read(schedule + '_runs.csv')
    assert len(runs) == len({x['run_id'] for x in runs}) == 18
    assert all(x['status']=='BLOCKED' and int(x['planned_before_validation']) == n
               and int(x['shared_candidates']) == n-15
               and int(x['unfilled_control_slots']) == (15 if x['arm']=='baseline' else 0) for x in runs)
for name, batch in [('Islam',[x for x in priority if not x['exact_review']]),
                    ('Pathirana',[x for x in pathirana if not x['hold']])]:
    page = (D / (name+'.html')).read_text(encoding='utf-8')
    photos, _ = json.JSONDecoder().raw_decode(page.split('const photos=',1)[1])
    assert hashes(photos) == hashes(batch)
    if name == 'Islam':
        assert hashes(photos[:20]) == hashes([x for x in first if not x['exact_review']])

# A direct match is a recorded group-level perceptual similarity edge, never an
# assertion about individual pixels, garment identity or independence.
inventory = read(S / 'scale_820/inventory.csv')
byhash = {x['sha256']:x for x in inventory}
assert hashes(full) == {x['sha256'] for x in inventory if x['source'] in ('Islam','Pathirana')}
guards = defaultdict(set)
for x in inventory:
    if x['status'] == 'protected':
        guards[x['group']].add('protected')
lock = json.loads((R / 'step7/evaluation_lock/manifest_v2.json').read_bytes())
for g in lock['fit_and_tuning_exclusions']['groups']:
    guards[g].add('protected')
for reason, items in [
    ('dispute family',read(J / 'dispute_hold.csv')),
    ('A or B assessment',read(S / 'reconciliation_821m/fold_full_held.csv')),
    ('Liu controls',read(S / 'negatives_821l/liu_controls.csv')),
    ('Liu assessment pool',[x for x in read(S / 'experiment_b_split/liu_native_review.csv')
                             if x['pool'] == 'Liu clean test candidate'])
]:
    for x in items:
        guards[byhash[x['sha256']]['group']].add(reason)
assert not {x['group'] for x in expanded} & guards.keys()
edges = defaultdict(list)
for e in read(S/'scale_820/similarity.csv') + read('pair_similarity.csv'):
    a,b = e['left'],e['right']
    for g,h in ((a,b),(b,a)):
        if h in guards:
            edges[g].append((int(e['distance']),h))
unit = {x['group']:x['unit'] for x in decisions + expanded}
near_units = {unit[g] for g in edges if g in unit}
warnings = []
for r in expanded + pathirana:
    g = r['group']
    near = sorted(set(edges[g]))
    kind = 'no direct match'
    if near:
        kind = 'direct group match'
    elif unit[g] in near_units:
        kind = 'related group match'
    elif r.get('linked_to_hold') == '1':
        kind = 'indirect only'
    elif 'linked_to_hold' in r:
        kind = 'no recorded link'
    if r.get('origin','previous') != 'previous':
        assert kind == ('indirect only' if r['linked_to_hold']=='1' else 'no recorded link')
    warnings.append(dict(case=r['case'],origin=r.get('origin','annotation queue'),group=g,
                         match=kind,nearest_distance=near[0][0] if near else '',
                         direct_groups=len(near),guard_types=' | '.join(sorted({k for _,h in near for k in guards[h]})),
                         matches=json.dumps(near)))
write('similarity_audit.csv', warnings)
units = defaultdict(list)
for row in all_new:
    units[row['unit']].append(row)
families = []
for u, items in sorted(units.items()):
    assert len({x['indirect_warning'] for x in items}) == 1
    families.append(dict(unit=u,queue='indirect' if items[0]['indirect_warning']=='1' else 'priority',
        first_review=int(u in archive_train),
        cases=' '.join(x['case'] for x in items),photos=len(items),
        explicit_aug=sum(int(x['augmented']) for x in items),
        archive_roles=' '.join(sorted({x['archive_split'] for x in items})),
        prior_confirmations=' '.join(x['exact_review'] for x in items if x['exact_review']),
        archive_labels=' '.join(sorted({x['archive_class'] for x in items})),
        prior_cases=' '.join(sorted({x['older_id'] for x in items if x['older_id']})),
        prior_pair_numbers=' '.join(sorted({x['pair_rank'] for x in items if x['pair_rank']})),
        approved=0))
assert Counter(x['queue'] for x in families) == {'priority':12,'indirect':13}
write('addition_groups.csv', sorted(families,key=lambda x:(x['queue']!='priority',-x['first_review'],x['unit'])))
print('Verified',len(inputs),'input digests, both blocked schedules, rosters, boxes, holds and review pages.')
print('Previous candidates',Counter(x['match'] for x in warnings if x['origin']=='previous'))
assert not any(edges[p['group']] or unit[p['group']] in near_units for p in pathirana if not p['hold'])
print('All 60 annotation candidates passed the direct group and family hold checks.')
