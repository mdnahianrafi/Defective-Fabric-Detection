import csv, io, json, zipfile
from collections import Counter
from pathlib import Path

with zipfile.ZipFile('../reconciliation_821m/Fabric_Detection_821M.zip') as z:
    rows=list(csv.DictReader(io.StringIO(z.read('fold_full_held.csv').decode())))
    exec(compile(z.read('metrics.py'),'metrics.py','exec'),scope:={})
pred={s:json.loads(Path(f'inference_{s}.json').read_text()) for s in (640,960)}

def match(boxes, predictions, confidence):
    left=set(range(len(boxes)))
    found={}
    for p in sorted(predictions,key=lambda p:-p['score']):
        if p['score']<confidence:
            continue
        overlap,i=max(((scope['iou'](p['xyxy'],boxes[i]),i) for i in left),default=(0,None))
        if overlap>=.5:
            found[i]=(round(overlap,5),p['type'])
            left.remove(i)
    return found

def save(name, data):
    with open(name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

boxes_out,photos,sizes=[],[],[]
for threshold, expected in [(.25,(39,33)),(.05,(42,37))]:
    counts=Counter()
    for r in rows:
        key=r['case']
        boxes=json.loads(r['xyxy'])
        a,b=[match(boxes,pred[s][key],threshold) for s in (640,960)]
        photo=Counter()
        for i,(x,y,u,v) in enumerate(boxes):
            size=((u-x)*(v-y))**.5*640/max(int(r['width']),int(r['height']))
            band='under 32' if size<32 else '32 to under 96' if size<96 else '96 and up'
            state='both' if i in a and i in b else '640 only' if i in a else '960 only' if i in b else 'neither'
            counts[band,state]+=1
            photo[state]+=1
            boxes_out.append(dict(confidence=threshold,case=key,box=i+1,xyxy=json.dumps(boxes[i]),size_at_640=round(size,3),band=band,outcome=state,iou640=a.get(i,('',))[0],iou960=b.get(i,('',))[0]))
        photos.append(dict(confidence=threshold,case=key,reference_boxes=len(boxes),both=photo['both'],only640=photo['640 only'],only960=photo['960 only'],neither=photo['neither']))
    totals=Counter()
    for band in ('under 32','32 to under 96','96 and up'):
        c={state:counts[band,state] for state in ('both','640 only','960 only','neither')}
        totals.update(c)
        sizes.append(dict(confidence=threshold,size_at_640=band,**c))
    assert (totals['both']+totals['640 only'],totals['both']+totals['960 only'])==expected
    print(threshold,dict(totals))
    print([(r['case'],r['both'],r['only640'],r['only960']) for r in photos if r['confidence']==threshold and (r['only640'] or r['only960'])])
save('resolution_stains.csv',boxes_out)
save('resolution_photos.csv',photos)
save('resolution_sizes.csv',sizes)
