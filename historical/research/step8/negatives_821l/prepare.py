"""Read-only audit of 8.21J. Write candidate tables only inside this directory."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageStat

D = Path(__file__).resolve().parent
S = D.parent
J = S / 'reconstruction_821j'
K = S / 'feasibility_821k'
sys.path[:0] = [str(K), str(J), str(S / 'eligibility_821g')]
import inputs as k
import binary as b

if not __debug__:
    raise RuntimeError('Run with assertions enabled')

queue = k.read(J / 'detection_queue.csv')
ledger = {r['id']: r for r in k.read(J / 'any_defect_ledger.csv')}
plans = {i: {role: k.read(J / f'fold_{i}_{role}.csv') for role in ('train', 'held')}
         for i in ('full', '1', '2', '3')}
train = {r['case']: r for r in k.train}


def save(name, rows):
    with (D / name).open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def check_photo(row):
    path = b.g.base / row['path']
    assert row['sha256'] not in k.ex['exact_image_sha256']
    assert row['path'] not in k.ex['local_paths'] and row['group'] not in b.g.blocked
    assert k.sha(path) == row['sha256']
    with Image.open(path) as im:
        im.load()
        assert im.size == (int(row['width']), int(row['height']))
    return path


def audit_plans():
    panels, counts, negatives = [], [], []
    early = {r['case']: r for r in k.read(S / 'completeness_814/coverage.csv')}
    audit = {r['case']: r for p in (S / 'split_821').glob('batch_??_audit.csv') for r in k.read(p)}
    for fold, data in plans.items():
        fit, held = data['train'], data['held']
        for field in ('case', 'sha256', 'group', 'unit', 'component'):
            assert not {r[field] for r in fit} & {r[field] for r in held}
        for role, rows in data.items():
            assert len(rows) == len({r['sha256'] for r in rows})
            for r in rows:
                assert (r['target'] == 'background') == (json.loads(r['xyxy']) == [])
                if role == 'held':
                    assert r['evidence'] == 'reviewed'
                    panels.append(dict(fold=fold, case=r['case'], source=r['source'],
                                       folder=Path(r['path']).parent.name, target=r['target'],
                                       unit=r['unit'], component=r['component'], sha256=r['sha256']))
            for src in ('Pathirana', 'Islam'):
                subset = [r for r in rows if r['source'] == src]
                if not subset:
                    continue
                neg = [r for r in subset if r['target'] == 'background']
                counts.append(dict(fold=fold, role=role, source=src, photos=len(subset),
                                   positive=len(subset)-len(neg), negative=len(neg),
                                   negative_units=len({r['unit'] for r in neg}),
                                   negative_components=len({r['component'] for r in neg}),
                                   stain_folder_negatives=sum('/stain/' in r['path'] for r in neg),
                                   negatives_with_warning=sum(int(r['soft_hold']) for r in neg)))
    assert len(panels) == len({r['sha256'] for r in panels}) == 244
    for r in k.train + k.held:
        if r['target'] != 'background':
            continue
        check_photo(r)
        case = r['case']
        prior = b.g.a[case]
        assert prior['target'] == 'no visible target' and prior['sha256'] == r['sha256']
        assert r['source'] == 'Pathirana' and r['evidence'] == 'reviewed'
        if case.startswith('W'):
            a = audit[case]
            assert a['decision'] == 'No visible defect' and not json.loads(a['boxes'])
            assert a['sha256'] == r['sha256'] and a['group'] == r['group']
            evidence = '8.21 explicit no visible defect'
        else:
            assert '/defect_free/' in r['path']
            a = early[case]
            assert a['absence_basis'] == 'explicit no visible defect' and a['sha256'] == r['sha256']
            assert a['evidence'] == 'whole-image review' and int(a['boxes']) == 0
            evidence = '8.14 explicit no visible defect'
        roles = {f'plan_{i}': next((role for role, rows in data.items()
                                   if any(t['case'] == case for t in rows)), 'excluded')
                 for i, data in plans.items()}
        negatives.append(dict(case=case, sha256=r['sha256'], unit=r['unit'], component=r['component'],
                              evidence=evidence, soft_hold=r['soft_hold'], **roles))
    assert len(negatives) == 44
    save('negatives.csv', negatives)
    save('evaluation.csv', panels)
    save('counts.csv', counts)
    print('Negative provenance', Counter(t['evidence'] for t in negatives))


def review_risks():
    earlier = {r['sha256']: r for r in k.read(S / 'scale_820/review_audit.csv')}
    result, linked = [], []
    assert len(queue) == len({r['sha256'] for r in queue}) == 34
    for q in queue:
        t = b.by[q['path']]
        j = ledger[q['id']]
        assert all(t[key] == q[key] == j[key] for key in ('group', 'sha256', 'path'))
        assert b.classify(t) == q['status'] == j['status']
        check_photo(t)
        group = t['group']
        prior = earlier.get(q['sha256'], {})
        excluded = set(prior.get('withhold_groups', '').split('|')) - {''}
        hard = b.closure({group} | excluded)
        for r in k.train:
            if r['group'] in hard and r['sha256'] != q['sha256']:
                linked.append(dict(review=q['id'], prior=prior.get('id', ''), case=r['case'],
                                   unit=r['unit'], component=r['component'], group=r['group'],
                                   link='explicit withhold' if r['group'] in excluded else 'group closure'))
        flagged = set().union(*(b.cache[g] for g in hard))
        present = any(r['sha256'] == q['sha256'] for r in k.train)
        assert present == (q['status'] == 'archive')
        assert not any(r['sha256'] == q['sha256'] for p in plans.values() for r in p['held'])
        result.append(dict(batch=q['batch'], id=q['id'], prior=prior.get('id', ''), source=t['source'],
                           existing_train=int(present), prior_status=q['status'], prior_hold=t['prior_hold'],
                           withhold_groups=len(excluded), other_fit_in_hard_or_withhold=sum(
                               r['group'] in hard and r['sha256'] != q['sha256'] for r in k.train),
                           linked_no_fit=len(hard & b.no_fit), warning=j['soft_hold'],
                           similarity_to_blocked=int(bool(flagged & b.g.blocked)),
                           similarity_to_validation=int(bool(flagged & b.val)),
                           pilot_history=prior.get('status', ''), disposition='await review and group reconciliation'))
    save('review_risks.csv', result)
    save('linked_train.csv', linked)
    print('Unique other training photos requiring reconciliation', len({r['case'] for r in linked}))
    print('Queue', Counter((r['source'], r['existing_train'], r['warning']) for r in result))


def screen_crops():
    review_groups = {q['group'] for q in queue}
    review_groups.update(g for r in k.read(S / 'scale_820/review_audit.csv')
                         if r['sha256'] in {q['sha256'] for q in queue} for g in r['withhold_groups'].split('|') if g)
    review_units = {min(b.closure([g])) for g in review_groups}
    review_components = {r['component'] for r in k.train if r['unit'] in review_units}
    fit_cases = {i: {r['case'] for r in plan['train']} for i, plan in plans.items()}
    rows = []
    for c in k.read(K / 'crop_screen.csv'):
        r = train[c['case']]
        assert all(r[key] == c[key] for key in ('sha256', 'unit', 'component', 'target', 'evidence', 'soft_hold'))
        x, y, u, v = json.loads(c['xyxy'])
        assert 0 <= x < u <= int(r['width']) and 0 <= y < v <= int(r['height']) and u-x == v-y == 320
        gap = min(max(x-right, y-bottom, left-u, top-v) for left, top, right, bottom in json.loads(r['xyxy']))
        assert gap >= 32 and abs(gap-float(c['clearance'])) <= .00051
        with Image.open(check_photo(r)) as im:
            patch = im.crop((x, y, u, v)).convert('L')
            sd = ImageStat.Stat(patch).stddev[0]
            mode_share = max(patch.histogram()) / (320*320)
        # QA flags are heuristics only. A textured patch can still contain an unmarked defect.
        reason = ('pending component' if c['component'] in review_components else
                  'parent warning' if c['soft_hold'] == '1' else
                  'flat or padding risk' if sd < 5 or mode_share > .5 else 'review candidate')
        rows.append(dict(**c, gray_sd=round(sd, 3), mode_share=round(mode_share, 4), screen=reason,
                         parent_in_train='|'.join(i for i, cases in fit_cases.items() if c['case'] in cases),
                         shortlist=0))
    used = set()
    for r in sorted(rows, key=lambda a: (a['evidence'] != 'reviewed', -float(a['clearance']), a['case'])):
        if r['screen'] == 'review candidate' and r['unit'] not in used:
            r['shortlist'] = 1
            used.add(r['unit'])
    assert len(rows) == 301
    save('crop_audit.csv', rows)
    print('Crop screening', Counter(r['screen'] for r in rows), 'shortlisted units', len(used))


def strip_controls():
    local = {Path(t['path']).name: t for t in k.inv if t['source'] == 'AITEX'}
    staged = {t['filename']: t for t in k.clean}
    blocked = {r['sha256'] for r in k.ref['items']} | set(k.ex['exact_image_sha256'])
    blocked.update(t['sha256'] for t in k.step6 if t['reference'] == 'AITEX source-clean')
    candidates = []
    for r in k.read(K / 'aitex.csv'):
        if r['status'] not in ('positive candidate', 'matched source-clean'):
            continue
        name = r['strip']
        if r['kind'] == 'local':
            t = local[name]
            h, path = t['sha256'], b.g.base / t['path']
        else:
            t = staged[name]
            h, path = t['byte_sha256'], k.stage / 'extracted_staging/clean' / t['relative_path']
        assert k.sha(path) == h and h not in blocked and r['fabric'] not in k.ex['aitex_all_roots_fabric_codes']
        key = hashlib.sha256(('20261213|' + h).encode()).hexdigest()
        candidates.append(dict(**r, sha256=h, order_key=key, pair=''))
    assert len(candidates) == len({r['sha256'] for r in candidates}) == 110
    for f in k.read(K / 'fabric.csv'):
        code = f['fabric']
        rows = sorted((t for t in candidates if t['fabric'] == code), key=lambda t: t['order_key'])
        positive = [t for t in rows if t['kind'] == 'local']
        negative = [t for t in rows if t['kind'] == 'staged clean']
        assert (len(positive), len(negative)) == (int(f['positive']), int(f['source_clean']))
        for i, (p, n) in enumerate(zip(positive, negative), 1):
            p['pair'] = n['pair'] = f'{code}-{i:02d}'
    assert Counter(Counter(t['pair'] for t in candidates if t['pair']).values()) == {2: 31}
    save('strip_controls.csv', candidates)
    print('AITEX proposed pairs', 31)


def liu_controls():
    rows = k.read(K / 'liu.csv')
    assert len(rows) == 2896 and all(t['train_allowed'] == '0' for t in rows)
    controls = [r for r in rows if r['status'] == 'reviewed']
    assert len(controls) == len({t['sha256'] for t in controls}) == 199
    assert all(t['sha256'] not in k.ex['exact_image_sha256'] for t in controls)
    save('liu_controls.csv', [dict(sha256=t['sha256'], texture=t['texture'], group=t['group'],
                                   near_photo_plan=t['near_photo_plan'], role='prior review only, source held')
                              for t in controls])


if __name__ == '__main__':
    audit_plans()
    review_risks()
    screen_crops()
    strip_controls()
    liu_controls()
