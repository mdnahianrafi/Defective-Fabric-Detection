"""Audit exported predictions against development labels only, without running a model."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'islam_multiclass_pilot.zip'
PRED = HERE / 'Pilot_01_Validation_Analysis.zip'


def corners(row):
    x, y, w, h = row[1:5]
    box = (x-w/2, y-h/2, x+w/2, y+h/2)
    assert w > 0 and h > 0 and all(-0.00001 <= v <= 1.00001 for v in box)
    return box


def iou(a, b):
    def area(box):
        return (box[2]-box[0]) * (box[3]-box[1])
    overlap = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return overlap / (area(a)+area(b)-overlap)


def rows(z, name):
    return [list(map(float, line.split())) for line in z.read(name).splitlines() if line.strip()]


def evaluate():
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == '93ebdfb58e8a4ba2cbeaae626379cb951dee6d71037f0adebe5739482cd90f35'
    split = json.loads((HERE.parent / 'assignments.json').read_bytes())
    val = {x['sha256']: x for x in split['validation']}
    assert len(val) == 54
    for key in ['sha256', 'group']:
        assert {x[key] for x in split['shared']}.isdisjoint(x[key] for x in val.values())
    log = (HERE.parent / 'colab_pilot_01.txt').read_text(encoding='utf8')
    counts = dict(re.findall(r'([0-9a-f]{64})\.jpg \(True, 1, 0, (\d+)\)', log))
    records = []
    with ZipFile(DATA) as data, ZipFile(PRED) as pred:
        assert pred.testzip() is None
        labels = json.loads(data.read('classes.json'))
        prefix = 'broken_button_validation/'
        for folder, ext in [('', '.jpg'), ('labels/', '.txt')]:
            assert sorted(p for p in pred.namelist() if p.endswith(ext)) == sorted(prefix+folder+k+ext for k in val)
        for k, entry in val.items():
            assert hashlib.sha256(data.read('images/val/'+k+'.jpg')).hexdigest() == k
            refs = rows(data, 'labels/val/'+k+'.txt')
            assert all(len(t) == 5 for t in refs)
            assert [t[0] for t in refs] == entry['class_ids']
            assert len(set(entry['class_ids'])) == 1
            for ref, original in zip(refs, entry['boxes'], strict=True):
                assert max(abs(a*640-b) for a,b in zip(corners(ref),original)) < 0.01
            pos = refs[0][0] == 0
            pp = rows(pred, prefix+'labels/'+k+'.txt')
            assert pp and all(len(p)==6 and p[0]==0 and .001 <= p[5] <= 1 for p in pp)
            pp.sort(key=lambda p: -p[5])
            assert len({tuple(p) for p in pp}) == len(pp)
            overlap = [max(iou(corners(p),corners(r)) for r in refs) for p in pp]
            if pos:
                assert len(refs)==1
            records.append(dict(sha256=k, source=Path(entry['path']).name.split('.rf.')[0],
                                label=labels[int(refs[0][0])], reference_boxes=len(refs),
                                predictions=len(pp), top_score=pp[0][5], second_score=pp[1][5] if len(pp)>1 else '',
                                button_iou=round(overlap[0],6) if pos else '',
                                top_hit=int(overlap[0]>=.5) if pos else '',
                                top_overlap_any_label=round(overlap[0],6),
                                boxes_ge_0p01=sum(p[5]>=.01 for p in pp),
                                boxes_ge_0p05=sum(p[5]>=.05 for p in pp),
                                boxes_ge_0p25=sum(p[5]>=.25 for p in pp)))
    records.sort(key=lambda r: (r['label'] != labels[0], -r['top_score']))
    pos = [r for r in records if r['label']==labels[0]]
    other = [r for r in records if r['label']!=labels[0]]
    assert {r['sha256']:str(r['predictions']-r['top_hit']) for r in pos} == counts
    print('ZIP SHA256', hashlib.sha256(PRED.read_bytes()).hexdigest())
    for r in records[:13]:
        print(*(r[k] for k in ('source','label','predictions','top_score','second_score','top_overlap_any_label')))
    for group in (pos,other):
        scores = [r['top_score'] for r in group]
        print(len(group),'images, boxes',sum(r['predictions'] for r in group),'min median max',min(scores),median(scores),max(scores))
    print('Other classes with top prediction overlapping an annotated box at IoU >= .5',
          Counter(r['label'] for r in other if r['top_overlap_any_label']>=.5))
    for t in [.001,.005,.01,.025,.05,.1,.25,.5]:
        print(t, sum(r['top_score']>=t and r['top_hit'] for r in pos), sum(r['top_score']>=t for r in other))
    with (HERE/'validation_scores.csv').open('w', newline='',encoding='utf8') as out:
        writer = csv.DictWriter(out,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == '__main__':
    evaluate()
