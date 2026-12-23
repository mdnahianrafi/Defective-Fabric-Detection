from pathlib import Path
import csv, hashlib, io, json, zipfile
from collections import Counter

root = Path(__file__).resolve().parent
data = root.parent / 'reconciliation_821m/Fabric_Detection_821M.zip'
result = root / 'Experiment_A_50_epochs_results.zip'
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))

def overlap(a,b):
    def area(x):
        return (x[2]-x[0])*(x[3]-x[1])
    w,h = [max(0,min(a[i+2],b[i+2])-max(a[i],b[i])) for i in (0,1)]
    return w*h/(area(a)+area(b)-w*h)

with zipfile.ZipFile(result) as z:
    assert z.testzip() is None
    marker = json.loads(z.read('epoch_0050.json'))
    assert marker['epoch'] == marker['config']['settings']['epochs'] == 50
    assert digest(data) == marker['config']['data']
    history = z.read('epoch_0050.csv')
    assert hashlib.sha256(history).hexdigest() == marker['hashes']['.csv']
    log = rows(history)
    assert [int(r['epoch']) for r in log] == list(range(1,51))
    print(log[0], log[-1]['time'], digest(result))
    metrics = json.loads(z.read('full_metrics.json'))
    pred = json.loads(z.read('predictions.json'))
with zipfile.ZipFile(data) as z:
    held = rows(z.read('fold_full_held.csv'))
    train = rows(z.read('fold_full_train.csv'))
assert len(train)==1111 and len(held)==len(pred)==39 and set(pred)=={r['case'] for r in held}
for key in ('sha256','component'):
    assert not {r[key] for r in held}.intersection(r[key] for r in train)
counts = Counter()
cases = []
for r in held:
    truth = json.loads(r['xyxy'])
    boxes = sorted([p for p in pred[r['case']] if p['score']>=.25],key=lambda p:-p['score'])
    decision = ('TP' if boxes else 'FN') if truth else ('FP' if boxes else 'TN')
    remaining = dict(enumerate(truth))
    typed = 0
    for p in boxes:
        score,idx = max(((overlap(p['xyxy'],b),i) for i,b in remaining.items()),default=(0,None))
        if score>=.5:
            del remaining[idx]
            typed += int(p['type']==r['target'])
    hits = len(truth)-len(remaining)
    counts.update({decision:1,'actual_boxes':len(truth),'predicted_boxes':len(boxes),'matched_boxes':hits,'correctly_typed':typed})
    cases.append([r['case'],r['path'],decision,len(truth),len(boxes),hits,len(remaining),len(boxes)-hits,typed])
assert all(metrics[k]==v for k,v in counts.items())
print(counts,Counter((c[2],bool(c[5]),bool(c[6])) for c in cases))
print([(c[0],c[2],c[3]) for c in cases if c[2] in ('FN','FP') or (c[2]=='TP' and not c[5])])
with (root/'cases.csv').open('w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['case','path','decision','actual','predicted','matched','missed','unmatched_predictions','correct_type_matches'])
    writer.writerows(cases)
