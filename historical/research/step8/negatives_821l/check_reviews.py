"""Check explicit review files. Never change annotations or training eligibility."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

J = Path(__file__).resolve().parent.parent / 'reconstruction_821j'
STEPS = {'01': '8.21J detection', '02': '8.21J review B'}
TYPES = {'Stain', 'Hole', 'Tear', 'Broken button', 'Foreign yarn', 'Sewing error',
         'Other', 'Button hike', 'Color defect'}


def read(name):
    with (J / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def expected(batch):
    inventory = {r['path']: r for r in read('inventory.csv')}
    result = []
    for q in read('detection_queue.csv'):
        if q['batch'] == batch:
            im = inventory[q['path']]
            if im['sha256'] != q['sha256']:
                raise ValueError('Queue identity changed')
            result.append(dict(id=q['id'], width=int(im['width']), height=int(im['height']), sha256=q['sha256']))
    return result


def check(batch, data):
    wanted = expected(batch)
    if data.get('step') != STEPS[batch] or len(data['answers']) != len(wanted):
        raise ValueError('Wrong review or incomplete list')
    counts = Counter()
    for a, identity in zip(data['answers'], wanted):
        case = identity['id']
        if any(a.get(key) != v for key, v in identity.items()) or not isinstance(a.get('notes'), str):
            raise ValueError(f'{case} identity or notes mismatch')
        boxes, label = a['boxes'], a['decision']
        if not isinstance(boxes, list) or label not in ('Visible defects', 'No visible defect', 'Uncertain'):
            raise ValueError(f'{case} incomplete decision')
        if (label == 'No visible defect' and boxes) or (label == 'Visible defects' and not boxes):
            raise ValueError(f'{case} decision conflicts with boxes')
        seen = set()
        for box in boxes:
            xy = box['xyxy']
            if box['type'] not in TYPES or len(xy) != 4 or not all(type(v) is int for v in xy):
                raise ValueError(f'{case} invalid box or type')
            x, y, u, v = xy
            if not (0 <= x < u <= a['width'] and 0 <= y < v <= a['height']) or tuple(xy) in seen:
                raise ValueError(f'{case} duplicate or out-of-bounds box')
            seen.add(tuple(xy))
        if any(t['type'] == 'Other' for t in boxes):
            counts['Other requires mapping'] += 1
        counts[label] += 1
    return dict(counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('detection', type=Path)
    parser.add_argument('controls', type=Path)
    args = parser.parse_args()
    for batch, path in [('01', args.detection), ('02', args.controls)]:
        print(batch, check(batch, json.loads(path.read_bytes())))
    print('Structure only. Resolve uncertain labels, other types and group conflicts before rebuilding.')
