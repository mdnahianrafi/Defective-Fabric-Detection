"""Prepare a single-target, development-only photo set."""
import csv, hashlib, io, json, runpy, zipfile
from collections import Counter
from pathlib import Path
from PIL import Image

D=Path(__file__).resolve().parent
S=D.parent
R=S.parent
sha=lambda b: hashlib.sha256(b).hexdigest()
if not __debug__:
    raise RuntimeError('Assertions required')
audit=runpy.run_path(str(S/'review_815/verify_return.py'))
pilot=audit['index'](S/'pilot_02/manifest.csv')
items={}
manifest=[]
for r in audit['records']:
    k=r['case']
    if r['disposition']!='development candidate':
        assert k=='T198'
        continue
    o=audit['options'][k]
    image=(audit['base']/o['path']).read_bytes()
    digest=sha(image)
    assert digest==audit['coverage'][k]['sha256']
    with Image.open(io.BytesIO(image)) as im:
        w,h=im.size
        assert im.format=='JPEG' and im.getexif().get(274,1)==1
        im.load()
    if k in audit['answers']:
        boxes=[b['xyxy'] for b in audit['answers'][k]['boxes']]
    else:
        boxes=json.loads(pilot[k]['xyxy'])
    if k in pilot:
        assert boxes==json.loads(pilot[k]['xyxy'])
    assert len(boxes)==r['accepted_boxes'] and (bool(boxes)==(r['target']!='no visible target'))
    lines=[]
    for x,y,u,v in boxes:
        assert 0<=x<u<=w and 0<=y<v<=h
        line=f'0 {(x+u)/(2*w):.10f} {(y+v)/(2*h):.10f} {(u-x)/w:.10f} {(v-y)/h:.10f}'
        _,a,b,c,d=map(float,line.split())
        assert max(abs(i-j) for i,j in zip([x,y,u,v],[(a-c/2)*w,(b-d/2)*h,(a+c/2)*w,(b+d/2)*h]))<.001
        lines.append(line+'\n')
    split=r['role']
    items[f'images/{split}/{k}.jpg']=image
    items[f'labels/{split}/{k}.txt']=''.join(lines).encode()
    manifest.append(dict(case=k,split=split,source=r['source'],unit=r['unit'],target=r['target'],
                         sha256=digest,width=w,height=h,boxes=len(boxes),xyxy=json.dumps(boxes)))
assert Counter((r['split'],bool(r['boxes'])) for r in manifest)=={('train',True):50,('train',False):13,('val',True):4,('val',False):4}
assert len({r['sha256'] for r in manifest})==71
assert not set(['T002','T003','T010','T030','T198']) & {r['case'] for r in manifest}
assert [sum(r['boxes'] for r in manifest if r['split']==t) for t in ['train','val']]==[58,5]
buf=io.StringIO()
writer=csv.DictWriter(buf,fieldnames=list(manifest[0]))
writer.writeheader()
writer.writerows(manifest)
items['manifest.csv']=buf.getvalue().encode()
items['data.yaml']=b'train: images/train\nval: images/val\nnames: [defect]\n'
items['checksums.json']=json.dumps({n:sha(b) for n,b in items.items()},sort_keys=True).encode()
archive=D/'combined_816.zip'
with zipfile.ZipFile(archive,'w') as z:
    for n,b in sorted(items.items()):
        z.writestr(zipfile.ZipInfo(n),b)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None and len(z.namelist())==145
(D/'manifest.csv').write_bytes(items['manifest.csv'])
print(sha(archive.read_bytes()))
