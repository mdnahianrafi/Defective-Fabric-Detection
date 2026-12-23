"""Compare references first, then rescore frozen predictions as sensitivity analysis."""
import csv, json, hashlib, io, zipfile
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment

root=Path(__file__).resolve().parent
def digest(b):
    return hashlib.sha256(b).hexdigest()

def iou(a,b):
    def area(x):
        return (x[2]-x[0])*(x[3]-x[1])
    w,h=[max(0,min(a[i+2],b[i+2])-max(a[i],b[i])) for i in (0,1)]
    return w*h/(area(a)+area(b)-w*h)

def agreement(a,b):
    if not a or not b:
        return []
    scores=np.array([[iou(x,y) for y in b] for x in a])
    # Prioritize number of qualifying pairs, then their summed overlap.
    weights=np.where(scores>=.5,1+min(scores.shape)+scores,0)
    return [(int(i)+1,int(j)+1,round(float(scores[i,j]),5))
            for i,j in zip(*linear_sum_assignment(weights,maximize=True)) if weights[i,j]]

def save(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

raw=(root/'step_8_21p_review.json').read_bytes()
review=json.loads(raw)
assert review['version']=='fabric-821p-v1'
with (root/'key.csv').open() as f:
    keys=list(csv.DictReader(f))
with zipfile.ZipFile(root.parent/'reconciliation_821m/Fabric_Detection_821M.zip') as z:
    held=list(csv.DictReader(io.StringIO(z.read('fold_full_held.csv').decode())))
held.sort(key=lambda r:digest(('821P|20261213|'+r['case']).encode()))
assert len(held)==len(keys)==len(review['rows'])==39
refs=[]
for n,(row,k,r) in enumerate(zip(held,keys,review['rows']),1):
    assert r['id']==k['id']==f'R{n:02}' and (row['case'],row['sha256'])==(k['case'],k['sha256'])
    a,b=json.loads(row['xyxy']),r['boxes']
    for x,y,u,v in b:
        assert 0<=x<u<=int(row['width']) and 0<=y<v<=int(row['height'])
    assert len({tuple(t) for t in b})==len(b)
    decision='positive' if b else r.get('decision')
    assert decision in ('positive','negative') and bool(b)==(decision=='positive')
    pairs=agreement(a,b)
    refs.append(dict(id=r['id'],case=k['case'],raw=r.get('decision'),effective=decision,old=len(a),new=len(b),
                     matched=len(pairs),old_only=len(a)-len(pairs),new_only=len(b)-len(pairs),
                     pairs_old_new_iou=json.dumps(pairs),original=json.dumps(a),reviewed=json.dumps(b)))
save('agreement.csv',refs)
print(digest(raw),Counter((bool(r['old']),bool(r['new'])) for r in refs))
print([(r['id'],r['case'],r['old'],r['new']) for r in refs if bool(r['old'])!=bool(r['new'])])
print(sum(r['matched'] for r in refs),sum(r['old_only']+r['new_only']>0 for r in refs))

def score(boxes,pred):
    remaining=dict(enumerate(boxes,1))
    pairs=[]
    for j,p in enumerate(sorted((p for p in pred if p['score']>=.25),key=lambda p:-p['score']),1):
        assert p['type']=='visible_stain'
        s,i=max(((iou(p['xyxy'],t),i) for i,t in remaining.items()),default=(0,None))
        if s>=.5:
            pairs.append((i,j,round(s,5)))
            del remaining[i]
    return pairs

with zipfile.ZipFile(root.parent/'results_821n/Experiment_A_50_epochs_results.zip') as z:
    predictions=json.loads(z.read('predictions.json'))
assert set(predictions)=={r['case'] for r in refs}
assert all(p['score']>=.25 for ps in predictions.values() for p in ps)
results=[]
for r in refs:
    ps=predictions[r['case']]
    item=dict(id=r['id'],case=r['case'],predicted=len(ps))
    for col in ['original','reviewed']:
        boxes=json.loads(r[col])
        pairs=score(boxes,ps)
        item[col+'_decision']=('TP' if ps else 'FN') if boxes else ('FP' if ps else 'TN')
        item[col+'_boxes']=len(boxes)
        item[col+'_hits']=len(pairs)
        item[col+'_pairs']=json.dumps(pairs)
    results.append(item)
save('sensitivity.csv',results)
for col in ['original','reviewed']:
    print(col,Counter(r[col+'_decision'] for r in results),sum(r[col+'_hits'] for r in results),sum(r[col+'_hits']>0 for r in results),sum(r[col+'_boxes'] for r in results))
print([(r['case'],r['original_decision'],r['reviewed_decision']) for r in results if r['original_decision']!=r['reviewed_decision']])
print([(r['case'],r['original_hits'],r['reviewed_hits']) for r in results if r['original_hits']!=r['reviewed_hits']])
