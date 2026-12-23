import json
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from pilot import score

if not __debug__:
    raise RuntimeError("Run Python with assertions enabled")
here = Path(__file__).resolve().parent
out = here/'expanded'
data = json.loads((out/'assignments.json').read_bytes())
classes = json.loads((out/'summary.json').read_bytes())['classes']
assert classes[0]=='Broken_button' and len(classes)==6
box = [0,0,10,10]
p = (.8,box)
assert score([], [box]) == (False,0,1,0)
assert score([p,p],[box]) == (True,1,0,1)
assert score([p],[],[[0,0,5,10]]) == (False,0,0,0)
assert score([p],[box],[box]) == (True,1,0,0)
assert score([p],[]) == (False,0,0,1)
assert score([(.9,[15,15,25,25]),p],[box]) == (False,1,0,1)
assert score([p],[[0,0,5,10]])[0]
for width in (3796,4096):
    starts = sorted(set(range(0,width-255,192)) | {width-256})
    assert set.union(*(set(range(x,x+256)) for x in starts)) == set(range(width))
    assert any(x<=250 and x+256>=265 for x in starts)
    assert all((250-x)+x==250 for x in starts if x<=250<x+256)

with ZipFile(out/'islam_multiclass_pilot.zip','w') as z:
    z.write(here/'pilot.py','pilot.py')
    z.writestr('classes.json',json.dumps(classes))
    for key,split in [('shared','train'),('validation','val')]:
        for r in data[key]:
            raw = (here.parents[1]/'Dataset Images/Dataset_for_Model'/r['path']).read_bytes()
            name = sha256(raw).hexdigest()
            assert name == r['sha256']
            z.writestr(f'images/{split}/{name}.jpg',raw)
            lines = []
            assert r['boxes'] and len(r['boxes'])==len(r['class_ids'])
            for cls,(x,y,X,Y) in zip(r['class_ids'], r['boxes']):
                assert 0<=cls<len(classes)
                cx,cy,w,h = (x+X)/1280,(y+Y)/1280,(X-x)/640,(Y-y)/640
                restored = [(cx-w/2)*640,(cy-h/2)*640,(cx+w/2)*640,(cy+h/2)*640]
                assert max(abs(a-b) for a,b in zip(restored,[x,y,X,Y]))<1e-6
                lines.append(f'{cls} {cx} {cy} {w} {h}')
            z.writestr(f'labels/{split}/{name}.txt','\n'.join(lines)+'\n')
with ZipFile(out/'islam_multiclass_pilot.zip') as z:
    assert len(set(z.namelist()))==2+2*(len(data["shared"])+len(data["validation"])) and z.testzip() is None
print('Development package and scorer checks passed')
