"""Independent checks on the staged package, frozen folds and descriptive controls."""
import csv
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

D = Path(__file__).resolve().parent
J = D.parent / 'reconstruction_821j'
sys.path.insert(0, str(D.parent / 'feasibility_821k'))
from diagnostic import apply, compare


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (D / name).open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def check():
    log = (D / 'validate.log').read_text(encoding='utf8')
    assert 'PASS synthetic scoring checks only' in log and 'Traceback' not in log
    baseline = []
    summary = []
    held_cases = set()
    inputs = read(D / 'fold_full_train.csv')
    review = read(D / 'review_decisions.csv')
    flagged = {t['case'] for t in read(D / 'archive_flags.csv')}
    assert len(flagged) == 651 and len(review) == 34
    current = {t['case']: t for t in inputs}
    assert len(current) == 1111
    for r in review:
        if r['action'] == 'retain prior group hold':
            assert r['id'] not in current and r['prior_case'] in ('Q03', 'Q10', 'Q15')
            continue
        t = current[r['id']]
        assert (t['sha256'], t['target'], t['xyxy']) == (r['sha256'], r['reviewed_type'], r['xyxy'])
        assert t['evidence'] == 'reviewed' and r['id'] not in flagged
    for mode in ('expanded', 'set aside flagged types', 'reviewed only'):
        rows = [t for t in inputs if mode == 'expanded' or t['evidence']=='reviewed'
                or (mode=='set aside flagged types' and t['case'] not in flagged)]
        if mode == 'set aside flagged types':
            save('sensitivity_train_only.csv', rows)
        counts = Counter(r['target'] for r in rows)
        summary.append(dict(scenario=mode, photos=len(rows), units=len({r['unit'] for r in rows}),
                            boxes=sum(len(json.loads(r['xyxy'])) for r in rows), negatives=counts['background'],
                            archive=sum(t['evidence']=='archive' for t in rows),
                            types=len(set(counts)-{'background'})))
    save('sensitivity_counts.csv', summary)
    digest, name = (D / 'SHA256.txt').read_text().split()
    with (D / name).open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == digest
    with zipfile.ZipFile(D / name) as z:
        assert {'metrics.py', 'within_source.py', 'prepare.py', 'faster_data.py'} <= set(z.namelist())
        assert len([x for x in z.namelist() if x.endswith('.jpg')]) == 1150
        for p in D.glob('fold_*_*.csv'):
            assert z.read(p.name) == p.read_bytes()
        assert z.read('metrics.py') == (J / 'metrics.py').read_bytes()
    nb = json.loads((D / 'YOLO26n_821M_Resume.ipynb').read_bytes())
    src = ''.join(nb['cells'][4]['source'])
    assert repr((D / 'colab_train.py').read_text(encoding='utf8')) in src and digest in src
    for fold in ['full','1','2','3']:
        fit = read(D / f'fold_{fold}_train.csv')
        held_path = f'fold_{fold}_held.csv'
        test = read(D / held_path)
        assert test == read(J / held_path)
        assert f'PASS {fold} train {len(fit)}' in log and f'PASS {fold} held {len(test)}' in log
        assert not held_cases.intersection(r['sha256'] for r in test)
        held_cases.update(r['sha256'] for r in test)
        for key in ('sha256','unit','component','case','group'):
            assert not {r[key] for r in fit} & {r[key] for r in test}
        baseline.extend(apply(fit,test,fold))
    assert len(held_cases)==244
    assert not held_cases.intersection(r['sha256'] for r in review)
    results = []
    for mode in ['full', 'cv']:
        a = [r for r in baseline if (r['fold']=='full')==(mode=='full')]
        for row in compare(a):
            if row['source'] != 'pooled':
                results.append(dict(plan=mode, **row))
    save('source_controls.csv', results)
    print('PASS reviewed identities, archive, notebook, 8 loader partitions, grouping and control panels')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    check()
