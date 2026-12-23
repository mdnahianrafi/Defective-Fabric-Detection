"""Compute separate checks from fold-specific held predictions, with no fitting or threshold search."""
import csv
import json
import math
import sys
from pathlib import Path

J = Path(__file__).resolve().parent.parent / 'reconstruction_821j'
sys.path.insert(0, str(J))
from metrics import score


def evaluate(folds, predictions, names):
    rows = [row for fold in folds.values() for row in fold]
    if set(folds) != set(predictions) or len(rows) != len({r['sha256'] for r in rows}):
        raise ValueError('Missing fold or repeated held photo')
    merged = {}
    for key, held in folds.items():
        batch = predictions[key]
        if set(batch) != {r['case'] for r in held} or merged.keys() & batch.keys():
            raise ValueError('Wrong held IDs')
        for r in held:
            calls = batch[r['case']]
            if not isinstance(calls, list):
                raise ValueError('Expected a list of predictions per image')
            for call in calls:
                x, y, u, v = call['xyxy']
                if not (call['type'] in names and 0.25 <= call['score'] <= 1
                        and 0 <= x < u <= int(r['width']) and 0 <= y < v <= int(r['height'])
                        and all(type(a) in (int, float) and math.isfinite(a) for a in (x, y, u, v, call['score']))):
                    raise ValueError('Invalid prediction')
        merged.update(batch)
    results = {}
    for src in sorted({r['source'] for r in rows}):
        group = [r for r in rows if r['source'] == src]
        panels = {src: group}
        if src == 'Pathirana':
            same = [r for r in group if '/stain/' in r['path']]
            if 0 < len(same) < len(group):
                panels['Pathirana_stain_folder_only'] = same
        for label, subset in panels.items():
            result = score(subset, {r['case']: merged[r['case']] for r in subset}, names)
            if not (result['TN'] + result['FP']) or not (result['TP'] + result['FN']):
                # On a one-sided panel, report supported rates only.
                for field in ('accuracy', 'balanced_accuracy', 'image_precision', 'image_f1'):
                    result[field] = None
            results[label] = result
    return results


def reference(keys):
    folds = {}
    for key in keys:
        with (J / f'fold_{key}_held.csv').open(encoding='utf-8-sig', newline='') as f:
            folds[key] = list(csv.DictReader(f))
    return folds


def self_test():
    names = json.loads((J / 'classes.json').read_bytes())
    for keys in [('full',), ('1', '2', '3')]:
        folds = reference(keys)
        empty = {key: {r['case']: [] for r in rows} for key, rows in folds.items()}
        results = evaluate(folds, empty, names)
        p = results['Pathirana']
        assert (p['FN'], p['TN']) == ((33, 6) if keys == ('full',) else (148, 36))
        assert p['balanced_accuracy'] == .5
        if 'Islam' in results:
            assert results['Islam']['specificity'] is None and results['Islam']['accuracy'] is None
            assert results['Pathirana_stain_folder_only']['TN'] == 25
        r = next(t for t in folds[keys[0]] if t['source'] == 'Pathirana' and t['target'] != 'background')
        empty[keys[0]][r['case']] = [dict(type='hole', score=.25, xyxy=json.loads(r['xyxy'])[0])]
        wrong = evaluate(folds, empty, names)['Pathirana']
        assert wrong['TP'] == wrong['matched_boxes'] == 1 and wrong['correctly_typed'] == 0
        empty[keys[0]].pop(r['case'])
        try:
            evaluate(folds, empty, names)
        except ValueError:
            continue
        raise AssertionError('Missing prediction ID was accepted')
    print('PASS synthetic scoring checks only')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    self_test()
