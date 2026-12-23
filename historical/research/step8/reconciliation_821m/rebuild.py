"""Reconcile two frozen 8.21J exports into a new development candidate."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

D = Path(__file__).resolve().parent
L = D.parent / 'negatives_821l'
sys.path.insert(0, str(L))
import check_reviews
import prepare as prep
from prepare import J, b, k, plans, queue

if not __debug__:
    raise RuntimeError('Enable assertions')

EXPORTS = {
    '01': ('detection', '2c1a09d7de34500bebf466c9ff97674e14bc90fb0c9584a62e914baeaa4e19dd'),
    '02': ('control', '6d172aff5f6bda2bc5a52b6aead64f6b0fa70750fbb2d17390f9dc4ea64a45e0')
}
names = k.load(J / 'classes.json')
risks = {r['id']: r for r in k.read(L / 'review_risks.csv')}
links = k.read(L / 'linked_train.csv')
prior = {r['id']: r for r in b.g.read('scale_820/review_audit.csv')}
held = {i: data['held'] for i, data in plans.items()}
weak = {'button_hike', 'color_defect', 'foreign_yarn'}


def save(name, rows):
    with (D / name).open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def answers():
    out = {}
    for batch, (name, digest) in EXPORTS.items():
        path = D / f'step_8_21j_{name}_review.json'
        assert k.sha(path) == digest
        data = k.load(path)
        print(name, check_reviews.check(batch, data))
        for a in data['answers']:
            assert a['id'] not in out
            assert a['decision'] in ('No visible defect', 'Visible defects')
            types = {box['type'].lower().replace(' ', '_') for box in a['boxes']}
            assert len(types) <= 1, 'Mixed labels require a per-box type schema'
            target = next(iter(types), 'background')
            if target == 'stain':
                target = 'visible_stain'
            assert target in names + ['background']
            out[a['id']] = target, [box['xyxy'] for box in a['boxes']]
    assert len(out) == len(queue) == 34
    return out


def reconcile():
    labels = answers()
    audit = []
    # A changed reference on a photograph does not determine sibling boxes.
    drop = {r['case'] for r in links if not r['prior']}
    assert len(drop) == 16 and all(prep.train[i]['evidence'] == 'archive' for i in drop)
    assert not drop & labels.keys()
    revised = {case: dict(t) for case, t in prep.train.items() if case not in drop}
    for q in queue:
        case = q['id']
        risk = risks[case]
        original = b.by[q['path']]
        prep.check_photo(original)
        group = q['group']
        assert original['sha256'] == q['sha256'] and original['group'] == group
        assert b.classify(original) == q['status'] and group not in b.no_fit
        assert not b.cache[group] & b.val and original['pixel_hash'] not in b.forbidden
        target, boxes = labels[case]
        old = revised.get(case)
        assert bool(old) == (q['status'] == 'archive')
        past = risk['prior']
        if past:
            assert prior[past]['sha256'] == q['sha256']
        if past in ('Q03', 'Q10', 'Q15'):
            assert b.g.a[past]['role'] == 'hold'
            action = 'retain prior group hold'
        else:
            if past:
                assert past == 'Q08' and b.g.a[past]['role'] == 'train'
                assert not int(risk['linked_no_fit']) and not int(risk['other_fit_in_hard_or_withhold'])
            action = 'replace archive' if old else 'add reviewed'
            revised[case] = dict(case=case, source=original['source'], path=q['path'],
                                 sha256=q['sha256'], group=group, unit=min(b.closure([group])),
                                 width=original['width'], height=original['height'], target=target,
                                 xyxy=json.dumps(boxes), evidence='reviewed', soft_hold=risk['warning'],
                                 archive_split=original['archive_split'], component='', role='train')
        audit.append(dict(id=case, batch=q['batch'], source=original['source'], sha256=q['sha256'],
                          prior_case=past, previous_review=prior.get(past, {}).get('reviewed', ''),
                          source_label=q['source_label'], old_training_type=old['target'] if old else '',
                          old_boxes=old['xyxy'] if old else '', reviewed_type=target, xyxy=json.dumps(boxes),
                          action=action, soft_hold=risk['warning'], related_fit=risk['other_fit_in_hard_or_withhold']))
    assert len({r['case'] for r in links}) == 69
    assert all((r['case'] in revised) == bool(r['prior']) for r in links)
    save('review_decisions.csv', audit)
    save('linked_decisions.csv', [dict(**r, action='unchanged, linked case remains held' if r['prior']
                                       else 'exclude sibling pending separate verification') for r in links])
    return list(revised.values())


def group_rows(rows):
    # Retain all earlier component links, even through a removed training image.
    for t in k.train + k.held + rows:
        b.join(t['group'], min(b.cache[t['group']]))
    for t in k.train + k.held:
        b.join(t['group'], t['component'])
    components = {}
    for r in rows + k.held:
        g = r['group']
        if g not in components:
            linked = b.closure([g])
            components.update(dict.fromkeys(linked, min(linked)))
    for t in rows:
        t['component'] = components[t['group']]
    return components


def write_plans(rows):
    components = group_rows(rows)
    training = {r['case']: r for r in rows}
    data, summary, checks = {}, [], []
    assert len(training) == len({r['sha256'] for r in rows}) == len(rows)
    assert len({b.by[r['path']]['pixel_hash'] for r in rows}) == len(rows)
    assert all(r['group'] not in b.no_fit for r in rows)
    for fold, original in held.items():
        test = [dict(t, component=components[t['group']]) for t in original]
        assert test == original
        blocked = {t['component'] for t in test}
        fit = [r for r in rows if r['component'] not in blocked]
        if fold == 'full':
            assert len(fit) == len(rows)
        else:
            assert all(training[t['case']]['sha256'] == t['sha256'] for t in test)
            old_excluded = prep.train.keys() - {t['case'] for t in plans[fold]['train']}
            assert not old_excluded & {t['case'] for t in fit}
        for key in ('sha256', 'case', 'group', 'unit', 'component'):
            assert not {r[key] for r in fit} & {r[key] for r in test}
        assert not {t['sha256'] for t in queue} & {t['sha256'] for t in test}
        data[fold] = dict(train=len(fit), held=len(test))
        for role, part in [('train', fit), ('held', test)]:
            counts = Counter(t['target'] for t in part)
            assert all((r['target'] == 'background') == (json.loads(r['xyxy']) == []) for r in part)
            assert all(t['role'] == role for t in part)
            save(f'fold_{fold}_{role}.csv', part)
            summary.append(dict(plan=fold, role=role, photos=len(part),
                                boxes=sum(len(json.loads(t['xyxy'])) for t in part),
                                units=len({t['unit'] for t in part}),
                                **{n: counts[n] for n in names + ['background']}))
            for src in sorted({t['source'] for t in part}):
                sub = [t for t in part if t['source'] == src]
                neg = [t for t in sub if t['target'] == 'background']
                checks.append(dict(plan=fold, role=role, source=src, photos=len(sub),
                                   positives=len(sub)-len(neg), negatives=len(neg),
                                   negative_units=len({t['unit'] for t in neg}),
                                   negative_components=len({t['component'] for t in neg}),
                                   reviewed=sum(t['evidence']=='reviewed' for t in sub),
                                   warnings=sum(int(t['soft_hold']) for t in sub)))
    save('plan_counts.csv', summary)
    save('source_counts.csv', checks)
    save('archive_flags.csv', [dict(case=r['case'], target=r['target'], unit=r['unit'],
                                   component=r['component'], sha256=r['sha256'])
                               for r in rows if r['target'] in weak and r['evidence']=='archive'])
    (D / 'plans.json').write_text(json.dumps(data, indent=2))
    (D / 'classes.json').write_text(json.dumps(names))
    print(summary[0], checks[:2])


if __name__ == '__main__':
    write_plans(reconcile())
