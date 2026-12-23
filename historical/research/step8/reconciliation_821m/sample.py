"""Optional blinded diagnostic sample, fixed before the next review."""
import base64
import csv
import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent
J = D.parent / 'reconstruction_821j'


def rank(stage, key):
    return hashlib.sha256(f'20261213|{stage}|{key}'.encode()).hexdigest()


def sample():
    groups = defaultdict(lambda: defaultdict(list))
    with (D / 'archive_flags.csv').open() as f:
        for row in csv.DictReader(f):
            groups[row['target']][row['unit']].append(row)
    selected = []
    for name, units in sorted(groups.items()):
        for u in sorted(units, key=lambda u: rank(name, u))[:10]:
            selected.append(min(units[u], key=lambda t: rank('photo', t['sha256'])))
    selected.sort(key=lambda t: rank('order', t['sha256']))
    assert len(selected) == len({r['unit'] for r in selected}) == 30
    with (D / 'fold_full_train.csv').open() as f:
        train = {r['case']: r for r in csv.DictReader(f)}
    with (D / 'review_decisions.csv').open() as f:
        seen = {train[r['id']]['unit'] for r in csv.DictReader(f) if r['id'] in train}
    photos = []
    with zipfile.ZipFile(D / 'Fabric_Detection_821M.zip') as archive:
        for i, t in enumerate(selected, 1):
            row = train[t['case']]
            assert row['evidence'] == 'archive' and row['unit'] not in seen
            raw = archive.read('pool/' + t['case'] + '.jpg')
            assert hashlib.sha256(raw).hexdigest() == t['sha256']
            t['id'] = f'M{i:02d}'
            photos.append(dict(id=t['id'], width=int(row['width']), height=int(row['height']),
                               sha256=t['sha256'], hints=[], src='data:image/jpeg;base64,' + base64.b64encode(raw).decode()))
    with (D / 'sample_key.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(selected[0]))
        w.writeheader()
        w.writerows(selected)
    prev = (J / 'DETECTION_REVIEW.html').read_text(encoding='utf8')
    head, tail = prev.split('const photos=', 1)
    _, tail = tail.split(', el=id=>', 1)
    html = head + 'const photos=' + json.dumps(photos) + ', el=id=>' + tail
    html = html.replace('8.21J detection', '8.21M').replace('step_8_21j_detection_review.json', 'step_8_21m_review.json')
    assert '8.21J' not in html and 'step_8_21m_review.json' in html
    (D / 'REVIEW.html').write_text(html, encoding='utf8')
    (D / 'detection_pending.csv').write_text('page,images,export\nREVIEW.html,30,step_8_21m_review.json\n')
    (D / 'test.cjs').write_bytes((J / 'test.cjs').read_bytes())


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    sample()
